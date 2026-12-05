# Numerical helpers shared by the flexible solvers. All work arrays follow the input precision.
_worktype(A, b) = promote_type(float(eltype(A)), float(eltype(b)))
# Projection-coefficient magnitudes give a cancellation scale without extra vector norms.
_breakdown(r, scale) = r <= 8 * eps(typeof(r)) * scale

# Column-pivoted QR also handles a rank-deficient projected problem.
_projected_solve(M, rhs) = qr(M, ColumnNorm()) \ rhs

function _empty_flexible_result(A, b, log, xex; reason = :zero_rhs, store_p = false, store_bases = false)
    F = _worktype(A, b)
    x = zeros(F, size(A, 2))
    log || return x
    h = ConvergenceHistory()
    h.isconverged = reason in (:zero_rhs, :stationary)
    h.data[:breakdown] = reason
    h.data[:sresnorm] = F[]
    h.data[:resnorm] = F[]
    h.data[:sols] = zeros(F, size(A, 2), 0)
    h.data[:basis] = zeros(F, size(A, 2), 0)
    (store_p || store_bases) && (h.data[:pbasis] = zeros(F, size(A, 2), 0))
    store_bases && (h.data[:wbasis] = iszero(norm(b)) ? zeros(F, length(b), 0) : reshape(F.(b / norm(b)), :, 1))
    xex !== nothing && (h.data[:err] = F[])
    return x, h
end
