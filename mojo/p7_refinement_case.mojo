from std.sys import argv
from std.math import sqrt, abs, exp, log
from p7_safetensors import parse_header, STEntry
from p7_trace_smol import Lin, make_lin, load_f32s, entry_off, weight_at, nib, matvec, rms_norm, mul32, add32, f2u, H, INTER, V, EPS


def header(data: List[UInt8]) raises -> Tuple[List[STEntry], Int]:
    var n = 0
    for i in range(8):
        n |= Int(data[i]) << (8 * i)
    return (parse_header(Span(data)[8:8+n]), 8+n)


def winner(x: List[Float32], exclude: Int = -1) -> Int:
    var best = -1
    for i in range(len(x)):
        if i != exclude and (best == -1 or x[i] > x[best]):
            best = i
    return best


def terminal(data: List[UInt8], head: Lin, x: List[Float32], norm: List[Float32]) -> List[Float32]:
    var empty = List[Float32]()
    return matvec(data, head, empty, rms_norm(x, norm))


def consume(mut state: List[Float32], var correction: List[Float32]):
    for r in range(H):
        state[r] = add32(state[r], correction[r])
    # The owned correction is destroyed on return; state retains its contribution.


def distribution_metrics(reference: List[Float32], arm: List[Float32]) -> String:
    var rt = Float64(reference[winner(reference)])
    var at = Float64(arm[winner(arm)])
    var rz = Float64(0)
    var az = Float64(0)
    var error = Float64(0)
    for i in range(V):
        rz += exp(Float64(reference[i]) - rt)
        az += exp(Float64(arm[i]) - at)
        var d = Float64(arm[i]) - Float64(reference[i])
        error += d * d
    var kl = Float64(0)
    for i in range(V):
        var lp = Float64(reference[i]) - rt - log(rz)
        var lq = Float64(arm[i]) - at - log(az)
        kl += exp(lp) * (lp - lq)
    return String(kl) + "," + String(sqrt(error / Float64(V)))


def smooth_margin(state: List[Float32], a: List[Float64]) -> Float64:
    var ss = Float64(0)
    var dot = Float64(0)
    for r in range(H):
        ss += Float64(state[r]) * Float64(state[r])
        dot += a[r] * Float64(state[r])
    return dot / sqrt(ss / Float64(H) + Float64(EPS))


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error("usage: p7_refinement_case CHECKPOINT PIN SEAM.bin OUT_DIR")
    var checkpoint = open(String(args[1]), "r").read_bytes()
    var pin = open(String(args[2]), "r").read_bytes()
    var seam = open(String(args[3]), "r").read_bytes()
    var output = String(args[4])
    if len(seam) != (INTER + 3 * H + V) * 4:
        raise Error("invalid seam length")
    var teacher_header = header(checkpoint)
    var te = teacher_header[0].copy()
    var tb = teacher_header[1]
    var pin_header = header(pin)
    var pe = pin_header[0].copy()
    var pb = pin_header[1]
    var name = String("model.layers.29.mlp.down_proj.weight")
    var teacher = make_lin(checkpoint, te, tb, name, H, INTER)
    var packed = make_lin(pin, pe, pb, name, H, INTER)
    var head = make_lin(checkpoint, te, tb, "model.embed_tokens.weight", V, H)
    if teacher.po != -1 or head.po != -1 or packed.po < 0:
        raise Error("expected original BF16 checkpoint and packed GLINT pin")
    var cells = load_f32s(pin, entry_off(pe, pb, "_glint_cells"), 256)
    var empty = List[Float32]()
    var activation = load_f32s(seam, 0, INTER)
    var residual = load_f32s(seam, 4 * INTER, H)
    var norm = load_f32s(seam, 4 * (INTER + H), H)
    var recorded_down = load_f32s(seam, 4 * (INTER + 2 * H), H)
    var recorded_logits = load_f32s(seam, 4 * (INTER + 3 * H), V)
    var parent: List[Float32] = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
    var down = matvec(checkpoint, teacher, empty, activation)
    var baseline = List[Float32]()
    var dense_state = List[Float32]()
    var weights = List[Float32]()
    for r in range(H):
        if f2u(down[r]) != f2u(recorded_down[r]):
            raise Error("checkpoint projection differs from recorded trace")
        var acc = Float32(0)
        for c in range(INTER):
            var j = r * INTER + c
            var w = parent[nib(pin, packed.ho, j)] * packed.scales[j // 64]
            weights.append(w)
            acc = add32(acc, mul32(w, activation[c]))
        baseline.append(add32(residual[r], acc))
        dense_state.append(add32(residual[r], down[r]))
    var full_logits = terminal(checkpoint, head, dense_state, norm)
    for i in range(V):
        if f2u(full_logits[i]) != f2u(recorded_logits[i]):
            raise Error("checkpoint terminal differs from recorded trace")
    var target = winner(full_logits)
    var fold_logits = terminal(checkpoint, head, baseline, norm)
    var rival = winner(fold_logits, target)
    var ss = Float64(0)
    var dot = Float64(0)
    var a = List[Float64]()
    for r in range(H):
        ss += Float64(baseline[r]) * Float64(baseline[r])
        var ar = Float64(norm[r]) * (Float64(weight_at(checkpoint, head, empty, target * H + r)) - Float64(weight_at(checkpoint, head, empty, rival * H + r)))
        a.append(ar)
        dot += ar * Float64(baseline[r])
    var inv = Float64(1) / sqrt(ss / Float64(H) + Float64(EPS))
    var gradient = List[Float64]()
    for r in range(H):
        gradient.append(inv * a[r] - dot * inv * inv * inv * Float64(baseline[r]) / Float64(H))
    var teacher_z = Float64(0)
    var fold_z = Float64(0)
    var teacher_max = Float64(full_logits[target])
    var fold_max = Float64(fold_logits[winner(fold_logits)])
    for i in range(V):
        teacher_z += exp(Float64(full_logits[i]) - teacher_max)
        fold_z += exp(Float64(fold_logits[i]) - fold_max)
    var kl_a = List[Float64]()
    for r in range(H):
        kl_a.append(Float64(0))
    for i in range(V):
        var benefit = exp(Float64(full_logits[i]) - teacher_max) / teacher_z - exp(Float64(fold_logits[i]) - fold_max) / fold_z
        for r in range(H):
            kl_a[r] += benefit * Float64(weight_at(checkpoint, head, empty, i * H + r)) * Float64(norm[r])
    var kl_dot = Float64(0)
    for r in range(H):
        kl_dot += kl_a[r] * Float64(baseline[r])
    var kl_gradient = List[Float64]()
    for r in range(H):
        kl_gradient.append(inv * kl_a[r] - kl_dot * inv * inv * inv * Float64(baseline[r]) / Float64(H))
    var scores = List[Float64]()
    var kl_scores = List[Float64]()
    var gradient_check = String("row,analytic,central_difference,absolute_error\n")
    var max_gradient_error = Float64(0)
    for r in range(H):
        var plus = baseline.copy()
        var minus = baseline.copy()
        plus[r] += Float32(0.001)
        minus[r] -= Float32(0.001)
        var finite = (smooth_margin(plus, a) - smooth_margin(minus, a)) / (Float64(plus[r]) - Float64(minus[r]))
        var error = abs(finite - gradient[r])
        max_gradient_error = max(max_gradient_error, error)
        gradient_check += String(r) + "," + String(gradient[r]) + "," + String(finite) + "," + String(error) + "\n"
    if max_gradient_error > 1e-6:
        raise Error("smooth terminal gradient failed finite differences")
    var gf = open(output + "/gradient_check.csv", "w")
    gf.write(gradient_check)
    var candidate_csv = String("channel,activation,predicted_pair_margin_change,predicted_kl_reduction,decoded_column_bytes\n")
    for c in range(INTER):
        var effect = Float64(0)
        var kl_effect = Float64(0)
        for r in range(H):
            var j = r * INTER + c
            var delta = weight_at(checkpoint, teacher, empty, j) - weights[j]
            effect += gradient[r] * Float64(mul32(delta, activation[c]))
            kl_effect += kl_gradient[r] * Float64(mul32(delta, activation[c]))
        scores.append(effect)
        kl_scores.append(kl_effect)
        candidate_csv += String(c) + "," + String(activation[c]) + "," + String(effect) + "," + String(kl_effect) + ",2304\n"
    var cf = open(output + "/candidates.csv", "w")
    cf.write(candidate_csv)
    var result = String("policy,columns,top1,teacher_margin,fixed_pair_margin,predicted_pair_change,max_live_correction_bytes,teacher_kl,logit_rmse\n")
    result += "checkpoint,1536," + String(target) + "," + String(full_logits[target] - full_logits[winner(full_logits, target)]) + "," + String(full_logits[target] - full_logits[rival]) + ",0,0,0,0\n"
    result += "fold,0," + String(winner(fold_logits)) + "," + String(fold_logits[target] - fold_logits[rival]) + "," + String(fold_logits[target] - fold_logits[rival]) + ",0,0," + distribution_metrics(full_logits, fold_logits) + "\n"
    var glint_down = matvec(pin, packed, cells, activation)
    var glint_state = residual.copy()
    for r in range(H):
        glint_state[r] = add32(glint_state[r], glint_down[r])
    var glint_logits = terminal(checkpoint, head, glint_state, norm)
    result += "full_glint_projection,1536," + String(winner(glint_logits)) + "," + String(glint_logits[target] - glint_logits[winner(glint_logits, target)]) + "," + String(glint_logits[target] - glint_logits[rival]) + ",0,0," + distribution_metrics(full_logits, glint_logits) + "\n"
    var counts: List[Int] = [1, 4, 16, 64, 256, 1536]
    var policies: List[String] = ["activation", "local_gradient", "negative_control", "kl_gradient"]
    var operands = String("policy,rank,channel,row,parent_weight,teacher_weight,input,delta,product,state_before,state_after\n")
    var events = String("policy,columns,rank,channel,event,live_correction_bytes\n")
    for policy in range(4):
        var order = List[Int]()
        for c in range(INTER):
            order.append(c)
        for i in range(INTER):
            var best = i
            for j in range(i + 1, INTER):
                var better = scores[order[j]] > scores[order[best]]
                if policy == 0:
                    better = abs(activation[order[j]]) > abs(activation[order[best]])
                elif policy == 2:
                    better = scores[order[j]] < scores[order[best]]
                elif policy == 3:
                    better = kl_scores[order[j]] > kl_scores[order[best]]
                if better:
                    best = j
            var tmp = order[i]
            order[i] = order[best]
            order[best] = tmp
        for count in counts:
            var state = baseline.copy()
            var predicted = Float64(0)
            for i in range(count):
                var c = order[i]
                var correction = List[Float32](capacity=H)
                predicted += scores[c]
                for r in range(H):
                    var j = r * INTER + c
                    var w = weight_at(checkpoint, teacher, empty, j)
                    var delta = w - weights[j]
                    var product = mul32(delta, activation[c])
                    correction.append(product)
                    if count == 1:
                        operands += policies[policy] + "," + String(i) + "," + String(c) + "," + String(r) + "," + String(weights[j]) + "," + String(w) + "," + String(activation[c]) + "," + String(delta) + "," + String(product) + "," + String(state[r]) + "," + String(add32(state[r], product)) + "\n"
                if count <= 16:
                    var prefix = policies[policy] + "," + String(count) + "," + String(i) + "," + String(c) + ","
                    events += prefix + "allocated_and_filled,2304\n"
                    consume(state, correction^)
                    events += prefix + "consumed_and_released,0\n"
                else:
                    consume(state, correction^)
            var logits = terminal(checkpoint, head, state, norm)
            if count == INTER:
                for r in range(H):
                    if abs(state[r] - dense_state[r]) > 0.001:
                        raise Error("full residual does not recover checkpoint state within 0.001")
                if winner(logits) != target:
                    raise Error("full residual changes teacher winner")
            result += policies[policy] + "," + String(count) + "," + String(winner(logits)) + "," + String(logits[target] - logits[winner(logits, target)]) + "," + String(logits[target] - logits[rival]) + "," + String(predicted) + ",2304," + distribution_metrics(full_logits, logits) + "\n"
    var af = open(output + "/arms.csv", "w")
    af.write(result)
    var of = open(output + "/operands.csv", "w")
    of.write(operands)
    var ef = open(output + "/lifetimes.csv", "w")
    ef.write(events)
    print("CASE checkpoint_matvec_and_logits_bit_exact target", target, "rival", rival)
    print("CASE smooth_gradient_max_absolute_error", max_gradient_error)
    print(result)
