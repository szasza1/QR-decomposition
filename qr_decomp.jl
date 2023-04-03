module QRFactor
using LinearAlgebra
import Base.:*
import Base.transpose

export HQR, GQR

struct GivensMatrix
    p::Int
    q::Int
    cos_t::Float64
    sin_t::Float64
end

struct HouseholderMatrix
    h::Vector
end

function (*)(A::GivensMatrix, B::AbstractMatrix)::AbstractMatrix
    B_r = copy(B) .|> Float64

    B_r[A.p, :] = A.cos_t * B[A.p, :] + A.sin_t * B[A.q, :]
    B_r[A.q, :] =  -A.sin_t * B[A.p, :] + A.cos_t * B[A.q, :]
    
    return B_r
end

function (*)(A::AbstractMatrix, B::GivensMatrix)::AbstractMatrix
    A_r = copy(A) .|> Float64    

    A_r[:, B.p] = B.cos_t * A[:, B.p] + -B.sin_t * A[:, B.q]
    A_r[:, B.q] = B.sin_t * A[:, B.p] + B.cos_t * A[:, B.q]

    return A_r
end

function matmul!(A::GivensMatrix, B::AbstractMatrix)
    temp = A.cos_t * B[A.p, :] + A.sin_t * B[A.q, :]
    B[A.q, :] =  -A.sin_t * B[A.p, :] + A.cos_t * B[A.q, :]
    B[A.p, :] = temp
end

function matmul!(A::AbstractMatrix, B::GivensMatrix)
    temp = B.cos_t * A[:, B.p] + -B.sin_t * A[:, B.q]
    A[:, B.q] = B.sin_t * A[:, B.p] + B.cos_t * A[:, B.q]
    A[:, B.p] = temp
end

function matmul!(A::HouseholderMatrix, B::AbstractMatrix)
    n = size(B,2) - length(A.h) + 1
    B[n:end, :] = B[n:end, :] - 2/(transpose(A.h) * A.h) * A.h * (transpose(A.h) * B[n:end, :])
end

Base.transpose(A::GivensMatrix) = GivensMatrix(A.p, A.q, A.cos_t, -A.sin_t)

function GQR(A::AbstractMatrix)
    n, m = size(A)
    Q = Matrix{Float64}(I, n, m)
    R = copy(A) .|> Float64

    for col = 1:m-1 
        for row = col + 1 : n
            if R[row, col] == 0
                continue
            end

            d = sqrt(R[row, col] ^ 2 + R[col, col] ^ 2)

            cos_t = R[col, col] / d 
            sin_t = R[row, col] / d
        
            G = GivensMatrix(col, row, cos_t, sin_t)

            matmul!(G, R)
            matmul!(Q, transpose(G))
        end
    end
    return Q, R
end

function HQR(A::AbstractMatrix)
    n = size(A, 2)
    Q = Matrix{Float64}(I, n, n)
    R = copy(A) .|> Float64

    for k=1:(n-1)
        a = R[k:n, k];
        h = (a - norm(a,2) * Matrix{Float64}(I, n-k+1, 1)) |> vec

        HH = HouseholderMatrix(h)
        matmul!(HH,R)
        matmul!(HH,Q)

    end
    return transpose(Q), R
end

end