include("./qr_decomp.jl")
using .QRFactor
using BenchmarkTools
using LinearAlgebra

BenchmarkTools.DEFAULT_PARAMETERS.samples = 1


function get_results(A::AbstractMatrix)::Dict
    res = Dict()

    q1,r1 = HQR(A)
    q2,r2 = GQR(A)
    q3,r3 = qr(A)

    res[:HQRPrec] = norm((q1 * r1).- A, 2)
    res[:GQRPrec] = norm((q2 * r2).- A, 2)
    res[:QRPrec] = norm((q3 * r3).- A, 2)

    res[:HQRTime] = @belapsed HQR($A)
    res[:GQRTime] = @belapsed GQR($A)
    res[:QRTime] = @belapsed qr($A)

    return res
end


function save_to_file(data::Dict, path::String)
    line = Any[]
    header = String[]
    write_header = false

    append!(header, ["matrixSize", "matrixType", "GQRTime", "HQRTime", "QRTime", "GQRPrec", "HQRPrec", "QRPrec"])

    append!(line,[
        data[:matrixSize],
        data[:matrixType],
        data[:GQRTime],
        data[:HQRTime],
        data[:QRTime],
        data[:GQRPrec],
        data[:HQRPrec],
        data[:QRPrec]
    ])

    line = join(string.(line), " ")
    header = join(header, " ")

    if(!isfile(path))
        write_header = true
    end

    open(path, "a") do io
        if write_header
            write(io, header, "\n")
        end

        write(io, line, "\n")
    end
end


output_path = "./run_results.txt"

type = "Real"
for instance in range(1,10)
    #n = (rand(1) * 1000)[1] |> round |> Int
    n = 100 * instance
    A = rand(n,n) * 1000

    res = get_results(A)
    res[:matrixSize] = string(n)
    res[:matrixType] = type
    
    save_to_file(res, output_path)
end


type = "BigInt"
for instance in range(1,10)
    #n = (rand(1) * 1000)[1] |> round |> Int
    n = 100 * instance
    A = (rand(n,n) * 999) .+ 1 .|> round .|> Int

    res = get_results(A)
    res[:matrixSize] = string(n)
    res[:matrixType] = type
    
    save_to_file(res, output_path)
end


type = "Int"
for instance in range(1,10)
    #n = (rand(1) * 1000)[1] |> round |> Int
    n = 100 * instance
    A = rand(n,n) * 100 .|> round .|> Int

    res = get_results(A)
    res[:matrixSize] = string(n)
    res[:matrixType] = type
    
    save_to_file(res, output_path)
end