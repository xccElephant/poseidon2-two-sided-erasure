#!/usr/bin/env python3
"""
Independent bit-for-bit witness verifier and LaTeX table generator.

Reads one or more JSON witness files (supporting both data/witnesses_v1.json and
data/witnesses.json schemas), independently verifies EVERY concrete witness
bit-for-bit against the pure Python reference specifications (Poseidon2-64
HorizenLabs/Plonky3 and Poseidon2-31 Plonky3 KoalaBear/Mersenne31), and
regenerates paper/tables/witness_table.tex.

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poseidon2_erasure.linalg import mat_vec
from poseidon2_erasure.specs_31 import P_KB, P_M31, make_plonky3_31
from poseidon2_erasure.specs_64 import LAMBDA_GOLD, P_GOLD, Poseidon2Goldilocks8


def parse_int(val) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return int(val.strip(), 0)
    raise ValueError(f"Cannot parse integer from {val!r}")


def parse_vec(vec):
    return [parse_int(v) for v in vec]


def compute_record_sha256(raw: dict) -> str:
    canon = json.dumps(
        {k: v for k, v in raw.items() if k != "verification_sha256"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def normalize_entry(raw: dict) -> dict:
    """Normalize both baseline and multi-core witness JSON schemas into canonical fields."""
    entry = dict(raw)

    # Detect field from explicit 'field' or prime 'p'
    field_raw = str(entry.get("field", "")).lower().strip()
    p_val = parse_int(entry["p"]) if "p" in entry else None
    if field_raw in ("gl", "goldilocks", "goldilocks64", "poseidon2-64", "poseidon2_64") or p_val == P_GOLD:
        field = "goldilocks"
    elif field_raw in ("kb", "koalabear", "koala_bear", "koala-bear") or p_val == P_KB:
        field = "kb"
    elif field_raw in ("m31", "mersenne31", "mersenne_31", "mersenne-31") or p_val == P_M31:
        field = "m31"
    else:
        fam = str(entry.get("family", "")).lower()
        if "64" in fam:
            field = "goldilocks"
        else:
            raise ValueError(f"Unknown field ({field_raw!r}, p={p_val!r}) in witness {entry.get('id')}")

    entry["field"] = field
    entry["t"] = int(entry.get("t", 8 if field == "goldilocks" else 16))
    entry["RF"] = int(entry.get("RF", entry.get("rf")))
    entry["RP"] = int(entry.get("RP", entry.get("rp")))
    entry["variant"] = str(entry.get("variant", "p3")).lower()
    entry["final_align"] = str(entry.get("final_align", "end")).lower()
    entry["mode"] = str(entry.get("mode", "block_diff_erasure")).strip()
    entry["mode_lower"] = entry["mode"].lower()
    entry["erased_lanes"] = [int(i) for i in entry.get("erased_lanes", [0, 1])]
    entry["block_pair"] = tuple(int(i) for i in entry.get("block_pair", [0, 1]))
    entry["skip_pair"] = tuple(int(i) for i in entry["pair"]) if "pair" in entry else None

    # Extract input/output vectors across supported schemas
    expected_outputs = None
    expected_projs = None
    if "inputs" in entry:
        inputs = [parse_vec(v) for v in entry["inputs"]]
    elif "witnesses" in entry and isinstance(entry["witnesses"], list):
        inputs = [parse_vec(w["x"]) for w in entry["witnesses"]]
        expected_outputs = [parse_vec(w["y"]) for w in entry["witnesses"] if "y" in w]
        expected_projs = [
            parse_vec(w["proj_m4inv_cff_minus_h"])
            for w in entry["witnesses"]
            if "proj_m4inv_cff_minus_h" in w
        ]
    elif "x_witness" in entry:
        inputs = [parse_vec(entry["x_witness"])]
        expected_outputs = [parse_vec(entry["y_output"])] if "y_output" in entry else None
        if "x_witness_2" in entry:
            inputs.append(parse_vec(entry["x_witness_2"]))
            if expected_outputs is not None and "y_output_2" in entry:
                expected_outputs.append(parse_vec(entry["y_output_2"]))
    elif "xs" in entry:
        inputs = [parse_vec(v) for v in entry["xs"]]
    elif "x1" in entry and "x2" in entry:
        inputs = [parse_vec(entry["x1"]), parse_vec(entry["x2"])]
    elif "x" in entry:
        inputs = [parse_vec(entry["x"])]
    else:
        raise ValueError(f"Witness {entry.get('id')} missing input vector(s)")

    entry["inputs"] = inputs
    entry["expected_outputs"] = expected_outputs
    entry["expected_projs"] = expected_projs

    h_raw = entry.get("h", entry.get("target_h", entry.get("target")))
    entry["h"] = parse_vec(h_raw) if h_raw is not None else None
    entry["deg_x"] = entry.get("deg_x", entry.get("deg_X"))
    entry["deg_res"] = entry.get("deg_res", entry.get("deg_R", entry.get("deg_Res")))
    entry["time_sec"] = entry.get("time_sec", entry.get("elapsed_sec"))
    entry["omp_threads"] = entry.get("omp_threads")
    return entry


def verify_witness_entry(raw: dict) -> dict:
    """Independently verify one witness entry bit-for-bit against pure Python reference specs."""
    wid = raw.get("id", "<unnamed>")
    if "verification_sha256" in raw:
        got_sha = compute_record_sha256(raw)
        assert got_sha == raw["verification_sha256"], f"[{wid}] verification_sha256 mismatch"

    e = normalize_entry(raw)
    field, t, RF, RP = e["field"], e["t"], e["RF"], e["RP"]
    mode = e["mode_lower"]
    inputs = e["inputs"]
    exp_outs = e["expected_outputs"]
    exp_projs = e["expected_projs"]

    assert len(inputs) >= 1, f"[{wid}] no input vectors"
    if len(inputs) >= 2:
        assert len({tuple(x) for x in inputs}) == len(inputs), f"[{wid}] duplicate witness inputs"

    if field == "goldilocks":
        assert t == 8, f"[{wid}] Only t=8 Goldilocks supported"
        perm = Poseidon2Goldilocks8(RF=RF, RP=RP, variant=e["variant"], final_align=e["final_align"])
        for idx, x in enumerate(inputs):
            assert len(x) == 8 and all(0 <= v < P_GOLD for v in x) and any(v != 0 for v in x)
            y, u_last = perm.permute_with_trace(x)
            if exp_outs is not None and idx < len(exp_outs):
                assert y == exp_outs[idx], f"[{wid}] output y mismatch on witness {idx}"
            cff = [(y[i] + x[i]) % P_GOLD for i in range(4)]

            if mode in (
                "collision_hstar",
                "multicollision_hstar",
                "preimage_hstar",
                "full_256bit_c_ff_and_c_noff_collision_h_star",
            ):
                min_cnt = 3 if mode == "multicollision_hstar" else (1 if mode == "preimage_hstar" else 2)
                assert len(inputs) >= min_cnt, f"[{wid}] expected >= {min_cnt} inputs"
                ref_h = e["h"] if e["h"] is not None else perm.compress_ff(inputs[0])
                assert cff == ref_h, f"[{wid}] C_FF mismatch"
                assert y[:4] == [0, 0, 0, 0], f"[{wid}] C_noFF != 0^4"
                for lane in range(4):
                    assert (u_last[4 + lane] - LAMBDA_GOLD * u_last[lane]) % P_GOLD == 0
                if exp_projs is not None and idx < len(exp_projs):
                    assert exp_projs[idx] == [0, 0, 0, 0]
            elif mode == "128bit_projected_c_ff_and_c_noff_collision_2d_nullspace":
                assert len(inputs) >= 2 and e["h"] is not None and len(e["h"]) == 4
                proj_ff = mat_vec(perm.M4_inv, [(cff[i] - e["h"][i]) % P_GOLD for i in range(4)], P_GOLD)
                proj_nf = mat_vec(perm.M4_inv, y[:4], P_GOLD)
                assert proj_ff[:2] == [0, 0] and proj_nf[:2] == [0, 0], f"[{wid}] 128b proj collision failed"
                for lane in (0, 1):
                    assert (u_last[4 + lane] - LAMBDA_GOLD * u_last[lane]) % P_GOLD == 0
                if exp_projs is not None and idx < len(exp_projs):
                    assert proj_ff == exp_projs[idx]
            elif mode in ("projected_preimage_cff", "128bit_projected_arbitrary_target_c_ff_preimage"):
                assert e["h"] is not None and len(e["h"]) == 4
                proj_ff = mat_vec(perm.M4_inv, [(cff[i] - e["h"][i]) % P_GOLD for i in range(4)], P_GOLD)
                for lane in e["erased_lanes"]:
                    assert proj_ff[lane] == 0, f"[{wid}] M4^-1(C_FF(x)-h)[{lane}] != 0"
                    assert (u_last[4 + lane] - LAMBDA_GOLD * u_last[lane]) % P_GOLD == 0
                if exp_projs is not None and idx < len(exp_projs):
                    assert proj_ff == exp_projs[idx]
            elif mode == "collision_cnoff":
                assert len(inputs) >= 2
                assert y[:4] == perm.compress_no_ff(inputs[0])
            elif mode == "collision_cff":
                assert len(inputs) >= 2
                assert cff == perm.compress_ff(inputs[0])
            else:
                raise ValueError(f"[{wid}] Unsupported Goldilocks mode: {e['mode']}")
    else:
        perm = make_plonky3_31(field, t, RF=RF, RP=RP, final_align=e["final_align"])
        p = perm.p
        a, b = e["block_pair"]
        for idx, x in enumerate(inputs):
            assert len(x) == t and all(0 <= v < p for v in x) and any(v != 0 for v in x)
            y, u = perm.permute_with_trace(x)
            if exp_outs is not None and idx < len(exp_outs):
                assert y == exp_outs[idx], f"[{wid}] output y mismatch on witness {idx}"
            ya, yb = y[4 * a : 4 * a + 4], y[4 * b : 4 * b + 4]
            ua, ub = u[4 * a : 4 * a + 4], u[4 * b : 4 * b + 4]

            if mode in (
                "block_diff_erasure",
                "projected_preimage_cnoff",
                "c_noff_block_diff",
                "c_noff_block_diff_rf3_skip",
                "simultaneous_c_noff_and_c_ff_block_diff",
            ):
                inv_noff = mat_vec(perm.M4_inv, [(ya[i] - yb[i]) % p for i in range(4)], p)
                for lane in e["erased_lanes"]:
                    assert inv_noff[lane] == 0, f"[{wid}] C_noFF block-diff lane {lane} != 0"
                    assert ua[lane] == ub[lane], f"[{wid}] u^({a})[{lane}] != u^({b})[{lane}]"
                if idx == 0 and raw.get("proj_cnoff"):
                    assert inv_noff == parse_vec(raw["proj_cnoff"])
                if mode == "simultaneous_c_noff_and_c_ff_block_diff":
                    cff = [(y[i] + x[i]) % p for i in range(8)]
                    inv_ff = mat_vec(perm.M4_inv, [(cff[i] - cff[4 + i]) % p for i in range(4)], p)
                    for lane in e["erased_lanes"]:
                        assert inv_ff[lane] == 0, f"[{wid}] C_FF block-diff lane {lane} != 0"
                    if idx == 0 and raw.get("proj_cff"):
                        assert inv_ff == parse_vec(raw["proj_cff"])
            elif mode == "projected_preimage_cff":
                cff = [(y[i] + x[i]) % p for i in range(8)]
                h = e["h"] if e["h"] is not None else [0] * 8
                diff = [(cff[i] - cff[4 + i] - (h[i] - h[4 + i])) % p for i in range(4)]
                inv_ff = mat_vec(perm.M4_inv, diff, p)
                for lane in e["erased_lanes"]:
                    assert inv_ff[lane] == 0 and u[lane] == u[4 + lane]
            elif mode == "collision_cnoff":
                assert len(inputs) >= 2 and y[:8] == perm.compress_no_ff(inputs[0])
            elif mode == "collision_cff":
                assert len(inputs) >= 2 and [(y[i] + x[i]) % p for i in range(8)] == perm.compress_ff(inputs[0])
            elif mode == "preimage_cnoff":
                assert e["h"] is not None and y[:8] == e["h"]
            elif mode == "preimage_cff":
                assert e["h"] is not None and [(y[i] + x[i]) % p for i in range(8)] == e["h"]
            else:
                raise ValueError(f"[{wid}] Unsupported Poseidon2-31 mode: {e['mode']}")

    return e


def fmt_int_tex(val) -> str:
    if val is None:
        return "---"
    n = int(val)
    return f"${f'{n:,}'.replace(',', '{,}')}$"


def fmt_time_tex(entry: dict) -> str:
    if entry.get("time_display"):
        return entry["time_display"]
    tsec = entry.get("time_sec")
    if tsec is None:
        return "---"
    tsec = float(tsec)
    if tsec < 0.01:
        return r"$< 0.01\,\mathrm{s}$"
    if tsec < 120.0:
        return f"${tsec:.2f}\\,\\mathrm{{s}}$"
    return f"${tsec / 60.0:.1f}\\,\\mathrm{{min}}$"


def default_spec_label(entry: dict) -> str:
    if entry.get("spec"):
        return entry["spec"]
    if entry["field"] == "goldilocks":
        return "HorizenLabs GL-8" if entry["variant"] == "hl" else "Plonky3 GL-8"
    if entry["field"] == "kb":
        return f"Plonky3 KB-{entry['t']}"
    return f"Plonky3 M31-{entry['t']}"


def default_target_label(entry: dict) -> str:
    if entry.get("target_label"):
        return entry["target_label"]
    m = entry["mode_lower"]
    sp = entry.get("skip_pair")
    if m == "simultaneous_c_noff_and_c_ff_block_diff":
        return r"$C_{\noFF}$ \& $C_{\FF}$, pair $(2,3)$"
    if m == "c_noff_block_diff_rf3_skip":
        return r"$C_{\noFF}$, $r_F{=}3$, pair $(4,5)$"
    if m in ("c_noff_block_diff", "block_diff_erasure"):
        p_txt = f"pair $({sp[0]},{sp[1]})$" if sp else r"$y^{(0)}{-}y^{(1)}$"
        return f"$C_{{\\noFF}}$, {p_txt}"
    if m == "full_256bit_c_ff_and_c_noff_collision_h_star" or "hstar" in m:
        return r"$h^*$ ($C_{\FF}$) \& $0^4$ ($C_{\noFF}$)"
    if m == "128bit_projected_c_ff_and_c_noff_collision_2d_nullspace":
        return r"$C_{\FF}$ \& $C_{\noFF}$ (2D null)"
    if m in ("projected_preimage_cff", "128bit_projected_arbitrary_target_c_ff_preimage"):
        return r"Arb.\ $h_{\mathrm{arb}}$ ($C_{\FF}$)"
    return m.replace("_", r"\_")


def default_outcome_label(entry: dict) -> str:
    if entry.get("outcome"):
        return entry["outcome"]
    m = entry["mode_lower"]
    ns = len(entry["inputs"])
    sol_tag = f" ({ns} sols)" if ns > 1 else ""
    if m == "full_256bit_c_ff_and_c_noff_collision_h_star":
        return r"\textbf{Full 256b collision}" + sol_tag
    if m == "multicollision_hstar":
        return f"\\textbf{{{ns}-way 256b multicoll.}}"
    if m == "128bit_projected_c_ff_and_c_noff_collision_2d_nullspace":
        return r"\textbf{128b proj.\ collision}" + sol_tag
    if m in ("128bit_projected_arbitrary_target_c_ff_preimage", "projected_preimage_cff"):
        if entry["RF"] == 6 and entry["RP"] == 0:
            return r"\textbf{6-full-rd 128b proj.}" + sol_tag
        return r"\textbf{128b proj.\ preimage}" + sol_tag
    if m == "simultaneous_c_noff_and_c_ff_block_diff":
        return r"\textbf{62b $C_{\noFF}{+}C_{\FF}$ diff}" + sol_tag
    if m in ("c_noff_block_diff", "c_noff_block_diff_rf3_skip", "block_diff_erasure"):
        return r"\textbf{62b $C_{\noFF}$ diff}" + sol_tag
    return r"\textbf{Verified witness}" + sol_tag


def default_solver_label(entry: dict) -> str:
    if entry.get("solver"):
        return entry["solver"]
    thr = entry.get("omp_threads")
    if thr:
        return f"C++ ({thr}t)"
    return "C++17"


def render_latex_table(verified_entries: list) -> str:
    """Render a clean booktabs LaTeX table body for inclusion via \\input{tables/witness_table.tex}."""
    p31 = [e for e in verified_entries if e["field"] != "goldilocks"]
    gl_full256 = [
        e
        for e in verified_entries
        if e["field"] == "goldilocks"
        and e["mode_lower"]
        in ("collision_hstar", "multicollision_hstar", "preimage_hstar", "full_256bit_c_ff_and_c_noff_collision_h_star")
    ]
    gl_proj_coll = [
        e
        for e in verified_entries
        if e["field"] == "goldilocks" and e["mode_lower"] == "128bit_projected_c_ff_and_c_noff_collision_2d_nullspace"
    ]
    gl_arb = [
        e
        for e in verified_entries
        if e["field"] == "goldilocks"
        and e["mode_lower"] in ("projected_preimage_cff", "128bit_projected_arbitrary_target_c_ff_preimage")
    ]
    handled = {id(x) for g in (p31, gl_full256, gl_proj_coll, gl_arb) for x in g}
    other = [e for e in verified_entries if id(e) not in handled]

    # Sort Poseidon2-31 neatly: KB-16, KB-24, M31-16
    field_order = {"kb": 0, "m31": 1}
    p31.sort(key=lambda e: (field_order.get(e["field"], 9), e["t"], e["RF"], e["RP"], e.get("id", "")))
    gl_full256.sort(key=lambda e: (e["RF"], e["RP"], 0 if e["variant"] == "hl" else 1))
    gl_proj_coll.sort(key=lambda e: (e["RF"], e["RP"], 0 if e["variant"] == "hl" else 1))
    gl_arb.sort(key=lambda e: (e["RF"], e["RP"], 0 if e["variant"] == "hl" else 1))

    has_start_align = any(e["final_align"] == "start" for e in verified_entries)

    sections = [
        (r"\textit{Poseidon2-31 (Unmodified Official Plonky3: KoalaBear $t \in \{16, 24\}$ \& Mersenne31 $t = 16$)}", p31),
        (r"\textit{Poseidon2-64 (Goldilocks $t = 8$): Full 256-Bit Collisions \& Preimages ($C_{\FF}(x_i) = h^*$ \& $C_{\noFF}(x_i) = 0^4$)}", gl_full256),
        (r"\textit{Poseidon2-64 (Goldilocks $t = 8$): 128-Bit Projected $C_{\FF} + C_{\noFF}$ Collisions (2D Nullspace, $I_0, I_1$ Skipped)}", gl_proj_coll),
        (r"\textit{Poseidon2-64 (Goldilocks $t = 8$): Arbitrary 256-Bit Target $h_{\mathrm{arb}}$ ($C_{\FF}$ 128-Bit Projected Preimages)}", gl_arb),
        (r"\textit{Additional Verified Witnesses}", other),
    ]

    lines = [
        "% Auto-generated by scripts/ingest_witnesses.py — do not edit by hand.",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Instance & $(R_F, R_P)$ & Target / Mode & $\deg_X$ & $\deg(\Res)$ & Verified Outcome & Solver & Time \\",
    ]

    for heading, grp in sections:
        if not grp:
            continue
        lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{{heading}}} \\\\")
        for e in grp:
            spec = default_spec_label(e)
            rnd = f"$({e['RF']}, {e['RP']})$"
            tgt = default_target_label(e)
            dx = fmt_int_tex(e.get("deg_x"))
            dr = fmt_int_tex(e.get("deg_res"))
            outc = default_outcome_label(e)
            slv = default_solver_label(e)
            tm = fmt_time_tex(e)
            lines.append(f"{spec} & {rnd} & {tgt} & {dx} & {dr} & {outc} & {slv} & {tm} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def load_json_entries(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "witnesses" in data:
        return data["witnesses"]
    raise ValueError(f"Unrecognized JSON schema in {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify concrete Poseidon2 witnesses and generate LaTeX table.")
    parser.add_argument(
        "--input",
        "-i",
        action="append",
        dest="inputs",
        help="Path to a witness JSON file (may be passed multiple times to merge).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(ROOT / "paper" / "tables" / "witness_table.tex"),
        help="Output LaTeX table path.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify all witnesses without writing the LaTeX output file.",
    )
    args = parser.parse_args(argv)

    if args.inputs:
        input_paths = [Path(p) for p in args.inputs]
    else:
        input_paths = [ROOT / "data" / "witnesses_v1.json"]
        if (ROOT / "data" / "witnesses.json").exists():
            input_paths.append(ROOT / "data" / "witnesses.json")

    raw_entries = []
    for p in input_paths:
        raw_entries.extend(load_json_entries(p))

    verified = []
    total_inputs = 0
    for raw in raw_entries:
        e = verify_witness_entry(raw)
        verified.append(e)
        total_inputs += len(e["inputs"])
        print(
            f"[PASS] {e.get('id', default_spec_label(e)):24s} | "
            f"{default_spec_label(e):16s} | RF={e['RF']}, RP={e['RP']} | "
            f"mode={e['mode']} | {len(e['inputs'])} input(s)"
        )

    print(f"[SUMMARY] Verified {len(verified)} witness entries ({total_inputs} distinct inputs) bit-for-bit.")

    if not args.check_only:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_latex_table(verified), encoding="utf-8")
        print(f"[OK] Wrote {len(verified)} verified witness row(s) to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
