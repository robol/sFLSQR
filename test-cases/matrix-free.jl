# Define a matrix-free version of an operator, that can be used in iterative solvers
# such as the ones in IterativeSolvers.jl

using LinearAlgebra
import Base: size, *, display, show
import LinearAlgebra: mul!

struct MatrixFreeOperator{T} <: LinearAlgebra.AbstractMatrix{T}
    m::Int
    n::Int
    matvec::Function
    transpose_matvec::Function
end

#display(A::MatrixFreeOperator) = begin
#    return print("MatrixFreeOperator of size ($(A.m), $(A.n))")
#end
#
#display(A::Adjoint{T, MatrixFreeOperator{T}}) where T = begin
#    return print("Adjoint MatrixFreeOperator of size ($(A.parent.n), $(A.parent.m))")
#end
#
#show(io::IOContext, mime::MIME{Symbol("text/plain")}, A::Adjoint{T, MatrixFreeOperator{T}}) where T = begin
#    print(io, "Adjoint MatrixFreeOperator of size ($(A.parent.n), $(A.parent.m))")
#end

Base.show(io::IO, A::MatrixFreeOperator) = begin
    print(io, "MatrixFreeOperator of size ($(A.m), $(A.n))")
end
Base.show(io::IO, mime::MIME{Symbol("text/plain")}, A::MatrixFreeOperator) = show(io, A)
Base.display(A::MatrixFreeOperator) = show(Base.stdout, A)

Base.show(io::IO, A::Adjoint{MatrixFreeOperator}) = begin
    return print("Adjoint MatrixFreeOperator of size ($(A.parent.m), $(A.parent.n))")
end
Base.show(io::IO, mime::MIME{Symbol("text/plain")}, A::Adjoint{MatrixFreeOperator}) = show(io, A)
Base.display(A::Adjoint{MatrixFreeOperator}) = show(Base.stdout, A)

#show(io::IOContext, mime::MIME{Symbol("text/plain")}, A::MatrixFreeOperator{T}) where T = begin
#    print(io, "MatrixFreeOperator of size ($(A.n), $(A.m))")
#end

# Overload operators
Base.size(A::MatrixFreeOperator) = (A.m, A.n)

(A::MatrixFreeOperator{T} * x::AbstractVector{T}) where T = begin
    return A.matvec(x)
end

(A::Adjoint{T, MatrixFreeOperator{T}} * y::AbstractVector{T}) where T = begin
    return A.parent.transpose_matvec(y)
end

LinearAlgebra.mul!(C, A::Adjoint{T, MatrixFreeOperator{T}}, B) where T = begin
    C[:] = A.parent.transpose_matvec(B)
    return C
end

LinearAlgebra.mul!(C, A::MatrixFreeOperator{T}, B) where T = begin
    C[:] = A.matvec(B)
    return C
end
