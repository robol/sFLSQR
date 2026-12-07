# Iteration-dependent flexible preconditioning promoting total variation (TV) regularity,
# to be used with flsqr / sflsqr / sflsmr through the keywords xtrunc and xtrunc_update.
#
# At iteration k, given the current iterate x_k, we use the IRLS (lagged diffusivity) weights
# of the isotropic TV functional
#
#      ω_i = β / sqrt( (D_v x_k)_i^2 + (D_h x_k)_i^2 + β^2 ),     0 < ω_i ≤ 1,
#
# which are ≈ 1 in flat regions and ≈ β / |∇x_k|_i across edges, and we define the new
# basis vector as z = τ_k(p) = M_k^{-1} p / ||M_k^{-1} p||, where
#
#      M_k = I + γ (D_v' Ω_k D_v + D_h' Ω_k D_h),      Ω_k = diag(ω).
#
# M_k^{-1} is one implicit step of the edge-preserving diffusion associated with the TV
# functional: basis vectors are smoothed in flat regions but not across the edges detected
# in the current iterate. The linear system with M_k is solved inexactly with a few CG steps,
# which is allowed by the flexible framework. The approach is in the spirit of TV-FGMRES and of
# other IRLS-based flexible Krylov methods (variable preconditioning from the current iterate).
#
# Parameters: β (edge threshold, in the units of the image intensity), γ (strength of the
# smoothing, in pixels^2: it should be scaled by 4 when the image resolution is doubled),
# cgiter (number of CG iterations for applying M_k^{-1}).

using SparseArrays
using LinearAlgebra
using IterativeSolvers

"""
    gradient_operators(m, n) -> Dv, Dh

Forward-difference discrete gradient of an m × n image (Neumann boundary conditions),
acting on the column-major vectorization vec(X). Dv differentiates along the first index
(rows), Dh along the second index (columns).
"""
function gradient_operators(m, n, ::Type{F} = Float64) where F
    # 1D forward differences, with a zero last row (Neumann boundary conditions)
    D1(k) = spdiagm(0 => [-ones(F, k - 1); zero(F)], 1 => ones(F, k - 1))

    Dv = kron(sparse(one(F)I, n, n), D1(m))  # vec(D1(m) * X)
    Dh = kron(D1(n), sparse(one(F)I, m, m))  # vec(X * D1(n)')
    return Dv, Dh
end

"""
    tv_weights(x, Dv, Dh, β)

IRLS weights for the isotropic TV functional, normalized in (0, 1].
"""
function tv_weights(x, Dv, Dh, β)
    β = eltype(x)(β)
    return β ./ sqrt.((Dv * x).^2 .+ (Dh * x).^2 .+ β^2)
end

"""
    TVDiffusionOperator(Dv, Dh, DvT, DhT, ω, γ)

Matrix-free representation of M = I + γ (Dv' Ω Dv + Dh' Ω Dh), Ω = diag(ω), so that changing
the weights does not require assembling a new sparse matrix. DvT and DhT are the (precomputed)
transposes of Dv and Dh, stored as sparse matrices.
"""
struct TVDiffusionOperator{F}
    Dv::SparseMatrixCSC{F, Int}
    Dh::SparseMatrixCSC{F, Int}
    DvT::SparseMatrixCSC{F, Int}
    DhT::SparseMatrixCSC{F, Int}
    ω::Vector{F}
    γ::F
    tmp::Vector{F}
end

TVDiffusionOperator(Dv, Dh, DvT, DhT, ω, γ) = TVDiffusionOperator(Dv, Dh, DvT, DhT, eltype(Dv).(ω), eltype(Dv)(γ), zeros(eltype(Dv), size(Dv, 1)))

Base.size(M::TVDiffusionOperator) = (size(M.Dv, 2), size(M.Dv, 2))
Base.size(M::TVDiffusionOperator, d::Integer) = d <= 2 ? size(M.Dv, 2) : 1
Base.eltype(::TVDiffusionOperator{F}) where F = F

function LinearAlgebra.mul!(y::AbstractVector, M::TVDiffusionOperator, x::AbstractVector)
    mul!(M.tmp, M.Dv, x); M.tmp .*= M.ω
    mul!(y, M.DvT, M.tmp)
    mul!(M.tmp, M.Dh, x); M.tmp .*= M.ω
    mul!(y, M.DhT, M.tmp, one(eltype(M)), one(eltype(M)))
    @. y = x + M.γ * y
    return y
end

Base.:*(M::TVDiffusionOperator, x::AbstractVector) = mul!(similar(x, eltype(M)), M, x)

"""
    tv_precond(Dv, Dh, ω, γ; cgiter = 30, DvT = sparse(Dv'), DhT = sparse(Dh'))

Return the function p -> M^{-1} p / ||M^{-1} p||, with M = I + γ (Dv' Ω Dv + Dh' Ω Dh), 
Ω = diag(ω). The system with M is solved approximately by cgiter steps of CG (matrix-free).
"""
function tv_precond(Dv, Dh, ω, γ; cgiter = 30, DvT = sparse(Dv'), DhT = sparse(Dh'))
    M = TVDiffusionOperator(Dv, Dh, DvT, DhT, ω, γ)

    return p -> begin
        z = cg(M, p; maxiter = cgiter)
        iszero(norm(z)) ? z : z / norm(z)
    end
end

"""
    tv_flexible_precond(Dv, Dh; β = 1e-2, γ = 400.0, cgiter = 30, every = 1) -> τ0, update

Return the initial truncation operator τ0 (isotropic smoothing, i.e., all weights equal to 1,
since x_0 = 0) and a function update(x, iter) to be passed as xtrunc_update to flsqr, sflsqr,
and sflsmr. The weights are recomputed from the current iterate every `every` iterations; in
the other iterations update returns nothing, and the solver keeps the current operator.
"""
function tv_flexible_precond(Dv, Dh; β = 1e-2, γ = 400.0, cgiter = 30, every = 1)
    N = size(Dv, 2)
    DvT = sparse(Dv'); DhT = sparse(Dh')
    τ0 = tv_precond(Dv, Dh, ones(eltype(Dv), N), γ; cgiter = cgiter, DvT = DvT, DhT = DhT)

    update = (x, iter) -> begin
        if iter % every == 0
            return tv_precond(Dv, Dh, tv_weights(x, Dv, Dh, β), γ; cgiter = cgiter, DvT = DvT, DhT = DhT)
        else
            return nothing
        end
    end

    return τ0, update
end
