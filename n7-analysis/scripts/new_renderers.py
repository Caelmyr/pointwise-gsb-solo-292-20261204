def render_strip_preview(result: dict, master_zip: Path) -> bytes:
    scale = 4
    W, H = 196 * scale, 136 * scale
    canvas = Image.new("RGB", (1640, 990), (18, 26, 30))
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_title = _font(25, bold=True)
    f_h = _font(17, bold=True)
    f_mono = _font(13, mono=True)
    f_leg = _font(12, mono=True)
    f_dec = _font(16)

    _draw_text(draw, (24, 14),
               "N-7  ONE STRIP PLAN  /  original master n7-crossed-native (196x136; x right, y down; angles CCW)",
               f_title, (255, 236, 170))
    adopted = result["adopted_strip"]
    _draw_text(draw, (24, 50),
               f"ADOPTED {adopted['lane'].upper()}-lane command: centres ({adopted['upper_center_x']:g},y=47) -> "
               f"({adopted['lower_center_x']:g},y=117), width w={adopted['width_px']:g} cells, "
               f"|dx/dy|={adopted['slope_abs_dx_dy']:.3f} <= 0.26, repeat drift +-{SHIFT_DELTA_X:g}",
               f_h, (143, 245, 197))

    with zipfile.ZipFile(master_zip) as z:
        a0 = _png_array(z.read("angle-0.png")).astype(float)
        dark = _png_array(z.read("dark.png")).astype(float)
        flat = _png_array(z.read("flat.png")).astype(float)
    bg = (a0 - dark) / np.maximum(flat - dark, 1)
    bg_img = Image.fromarray(np.clip(bg * 255, 0, 255).astype(np.uint8), "L").convert("RGB")
    ox, oy = 24, 86
    canvas.paste(bg_img.resize((W, H), Image.NEAREST), (ox, oy))

    def P(x, y):
        return (ox + x * scale, oy + y * scale)

    gate = load_gate(input_dir())
    for y in (GATE_Y_UPPER, GATE_Y_LOWER):
        draw.line([P(0, y), P(195, y)], fill=(255, 255, 255, 90), width=1)
        for x0, x1 in gate_row_runs(gate["open"], y):
            draw.rectangle([P(x0, y - 0.35), P(x1 + 1, y + 0.35)], fill=(255, 214, 64, 235))

    cu, cl, w = adopted["upper_center_x"], adopted["lower_center_x"], adopted["width_px"]
    yu, yl = GATE_Y_UPPER, GATE_Y_LOWER
    poly_nom = [P(cu - w / 2, yu), P(cl - w / 2, yl), P(cl + w / 2, yl), P(cu + w / 2, yu)]
    draw.polygon(poly_nom, fill=(80, 170, 255, 55), outline=(120, 200, 255, 255))
    reach_env = w / 2 + SHIFT_DELTA_X
    poly_env = [P(cu - reach_env, yu), P(cl - reach_env, yl),
                P(cl + reach_env, yl), P(cu + reach_env, yu)]
    draw.line(poly_env + [poly_env[0]], fill=(180, 220, 255, 170), width=1)

    alt = next(m for m in result["strip_menu"] if m["lane"] == "right" and m["width_px"] == 12.0)
    au, al, aw = alt["upper_center_x"], alt["lower_center_x"], alt["width_px"]
    alt_poly = [P(au - aw / 2, yu), P(al - aw / 2, yl), P(al + aw / 2, yl), P(au + aw / 2, yu)]
    draw.line(alt_poly + [alt_poly[0]], fill=(247, 176, 106, 230), width=3)

    for row in result["station_trace"]:
        x, y = row["original_xy"]
        px, py = P(x + 0.5, y + 0.5)
        if not row["master_supported"]:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(234, 125, 143, 255), width=2)
        if row["merged_supported"]:
            if not row["master_supported"]:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 209, 74, 255))
            else:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(64, 220, 170, 235))
        else:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(234, 125, 143, 255), width=2)

    ax, ay = ANCHOR_SITE_XY
    draw.line([P(ax - 5, ay), P(ax + 5, ay)], fill=(255, 80, 220, 255), width=2)
    draw.line([P(ax, ay - 5), P(ax, ay + 5)], fill=(255, 80, 220, 255), width=2)
    draw.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 120, 120, 255), width=2)

    # right information column
    px0 = 840
    _draw_text(draw, (px0, 86), "STRIP MENU (real gate-run centres)", f_h, (255, 236, 170))
    lines = [
        "LANE LEFT  ring (49,82)  22 missing stations 78-99",
        "  upper [56,73] c=64.5 ; lower [69,88] c=78.5",
    ]
    for m in (m for m in result["strip_menu"] if m["lane"] == "left"):
        lines.append(f"  w={m['width_px']:>4.0f} gateU={int(m['upper_gate_legal'])} gateL={int(m['lower_gate_legal'])} "
                     f"robust={m['robust_missing_stations_covered']}/22 minM={m['tightest_margin_cells']:+.2f}")
    lines += ["", "LANE RIGHT ring (141,82) 22 missing 78-99",
              "  upper [160,177] c=168.5 ; lower long [150,166] c=158.0",
              "  singleton x=148 and closed x=149 excluded"]
    for m in (m for m in result["strip_menu"] if m["lane"] == "right"):
        lines.append(f"  w={m['width_px']:>4.0f} gateU={int(m['upper_gate_legal'])} gateL={int(m['lower_gate_legal'])} "
                     f"robust={m['robust_missing_stations_covered']}/22 minM={m['tightest_margin_cells']:+.2f}")
    y = 116
    for line in lines:
        _draw_text(draw, (px0, y), line, f_mono, (214, 232, 226))
        y += 19

    rep = result["ring_comparison"]["left"]["strip_restricted_replay"]
    arch = result["ring_comparison"]["left"]["archival_whole_bag_paired_loop"]
    other = result["ring_comparison"]["right"]
    y += 6
    _draw_text(draw, (px0, y), "REPLAY, ADOPTED STRIP + ONE HISTORY BAG", f_h, (143, 245, 197))
    y += 28
    for line in [
        f"bag: {result['ring_comparison']['left']['replay_bag']}",
        f"strip-restricted decision: {rep['decision']} | charge: {rep['signed_charge']}",
        f"merged contour: {rep['supported_samples']}/177 supported, {rep['missing_samples']} missing",
        f"strip overlap samples={rep['strip_overlap_samples']} conflicts={rep['overlap_conflicts']}",
        f"archival whole-bag revisit charge: {arch['signed_charge']} ({arch['decision']})",
        "RIGHT ring under this one strip:",
        f"  new coverage={other['coverage_from_the_single_adopted_strip']} ; still owes "
        f"{other['missing_station_count']} stations {other['missing_station_indices'][0]}..{other['missing_station_indices'][-1]}",
        f"  its w12 lane robust full={other['alternative_lane_width12_command']['robust_full_cover']} ; "
        f"old right bag charge={other['archival_whole_bag_paired_loop']['signed_charge']}",
    ]:
        _draw_text(draw, (px0, y), line, f_mono, (226, 243, 227))
        y += 20

    _draw_text(draw, (24, 640),
               "dots: teal=master four-state support ; amber=original gap cell filled by the adopted-strip replay ; "
               "red ring=original missing arc (stations 78-99)", f_leg, (210, 228, 222))
    _draw_text(draw, (24, 662),
               "geometry: blue=adopted band w12 (thin line = +-0.25 drift envelope) ; orange=right-lane w12 alternative ; "
               "yellow=gate-open centres at y=47/117 ; magenta cross=anchor site (69,82)", f_leg, (210, 228, 222))

    draw.rounded_rectangle([24, 704, 1616, 972], radius=12, fill=(30, 42, 48), outline=(70, 96, 100), width=2)
    _draw_text(draw, (44, 720), "DECISION", f_h, (255, 214, 120))
    _draw_wrapped(draw, result["overall_decision"], f_dec, 1540, (232, 242, 236), line_gap=6)
    return _png_bytes(canvas)


def render_receiver_preview(result: dict) -> bytes:
    bags = result["bags"]
    canvas = Image.new("RGB", (1620, 1300), (18, 26, 30))
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_title = _font(25, bold=True)
    f_h = _font(17, bold=True)
    f_case = _font(12, mono=True)
    f_mono = _font(12, mono=True)
    f_batch = _font(17, bold=True)
    decision_color = {"accept": (90, 230, 150), "reject": (240, 110, 120), "hold": (250, 200, 90)}

    _draw_text(draw, (24, 14),
               "N-7 SPIN-PORT RECEIVER LEDGER S41-S46  —  signed q=(R-L)/J on guard.png (128 original cells, equal area weight)",
               f_title, (255, 236, 170))
    pre = result["prerequisites"]
    anchor_txt = " | ".join(f"{a['role']}={a['status']}" for a in pre["anchoring"])
    _draw_wrapped(draw,
                  f"Prerequisites verified on the immutable originals: archival signed left contour charge="
                  f"{pre['archival_signed_contour']} ({pre['archival_contour_decision']}); independent biased axis at "
                  f"(69,82), expected {ANCHOR_EXPECTED_DEG}deg +- {ANCHOR_TOL_DEG:g}deg -> {anchor_txt}.",
                  f_h, 1580, (143, 245, 197), line_gap=4)

    card_w, card_h, cell = 790, 360, 16
    for i, bag in enumerate(bags):
        col, row = i % 2, i // 2
        x0 = 24 + col * (card_w + 16)
        y0 = 108 + row * 372
        dec = bag["decision"]
        color = decision_color[dec]
        led = bag["window_signed_ratio_bounds"]
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=12,
                               fill=(27, 38, 44), outline=(70, 96, 100), width=2)
        draw.rectangle([x0, y0, x0 + 10, y0 + card_h], fill=color)
        _draw_text(draw, (x0 + 22, y0 + 12),
                   f"{bag['receiver_id']}   {dec.upper()}   Q in [{led['Q_min_over_all_guard']:+.3f}, "
                   f"{led['Q_max_over_all_guard']:+.3f}]   line +{GUARD_ACCEPT_LINE:g}",
                   f_h, color)
        case = bag["evidence_case"]
        _draw_text(draw, (x0 + 22, y0 + 42), case[:104], f_case, (200, 220, 214))

        gx, gy = x0 + 20, y0 + 68
        cell_map = {(c["x"], c["y"]): c for c in bag["guard_cells"]}
        for y in range(16):
            for x in range(24):
                cx, cy = gx + x * cell, gy + y * cell
                c = cell_map.get((x, y))
                if c is None:
                    fillc = (12, 18, 22)
                elif c["status"] == "physical_contradiction":
                    fillc = (255, 60, 70)
                else:
                    qmid = (c["q_low"] + c["q_high"]) / 2
                    t = max(-1.0, min(1.0, qmid))
                    if t >= 0:
                        fillc = (int(30 + (143 - 30) * t), int(44 + (245 - 44) * t),
                                 int(53 + (197 - 53) * t))
                    else:
                        t = -t
                        fillc = (int(30 + (234 - 30) * t), int(44 + (125 - 44) * t),
                                 int(53 + (143 - 53) * t))
                draw.rectangle([cx, cy, cx + cell - 1, cy + cell - 1], fill=fillc, outline=(10, 16, 18))
                if c is not None and c["status"] == "ok" and (c["q_high"] - c["q_low"]) > 0.25:
                    draw.line([cx + 2, cy + cell - 3, cx + cell - 3, cy + 2],
                              fill=(255, 255, 255, 160), width=1)
                if c is not None and c["status"] == "physical_contradiction":
                    draw.line([cx + 3, cy + 3, cx + cell - 4, cy + cell - 4], fill=(255, 255, 255), width=2)
                    draw.line([cx + cell - 4, cy + 3, cx + 3, cy + cell - 4], fill=(255, 255, 255), width=2)
        draw.rectangle([gx - 1, gy - 1, gx + 24 * cell, gy + 16 * cell], outline=(150, 180, 180), width=1)

        sc = bag["channel_supported_guard_cells"]
        cal = bag["calibration"]
        sx, sy = gx + 24 * cell + 14, gy + 2
        facts = [
            f"guard cells {bag['guard_cell_count']}",
            f"sup R={sc['R']} L={sc['L']} J={sc['J']}",
            f"conflict cells {len(bag['conflict_cells'])}",
            "dark/full spans ADU:",
            f"  R {cal['R']['span_adu']:.0f}",
            f"  L {cal['L']['span_adu']:.0f}",
            f"  J {cal['J']['span_adu']:.0f}",
            "colour = q mid",
            "mint +R / rose -L",
            "hatch = wide interval",
            "red X = R+L=J clash",
        ]
        for j, line in enumerate(facts):
            _draw_text(draw, (sx, sy + j * 19), line, f_mono, (214, 232, 226))
        if bag["conflict_cells"]:
            cc = ", ".join(f"({c['x']},{c['y']})" for c in bag["conflict_cells"])
            _draw_text(draw, (x0 + 20, y0 + card_h - 24), "conflict native cells: " + cc,
                       f_case, (255, 150, 150))

    bd = result["batch_disposition"]
    banner = (f"BATCH DISPOSITION  ->  ACCEPT (接回): {bd['accept']}    REJECT (退): {bd['reject']}    "
              f"HOLD (待补): {bd['hold']}.   R-dominant positive q binds to the signed +1/2 left ring and the "
              f"verified {ANCHOR_EXPECTED_DEG}deg easy axis; S42 is the reversed-chirality seat, S45 the R+L=J contradiction.")
    draw.rounded_rectangle([24, 1232, 1596, 1284], radius=10, fill=(30, 42, 48), outline=(255, 214, 120), width=2)
    _draw_wrapped(draw, banner, f_batch, 1540, (255, 214, 120), line_gap=2)
    return _png_bytes(canvas)


def _png_bytes(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()
