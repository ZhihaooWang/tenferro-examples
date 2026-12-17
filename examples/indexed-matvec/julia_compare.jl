# Julia CPU baseline using BLAS and an analytic matrix gradient.

using LinearAlgebra
using SHA

function decode_le_u64(bytes)
    length(bytes) % 8 == 0 || error("incomplete little-endian 64-bit word")
    values = Vector{UInt64}(undef, length(bytes) ÷ 8)
    for position in eachindex(values)
        offset = 8 * (position - 1)
        word = zero(UInt64)
        for byte in 0:7
            word |= UInt64(bytes[offset + byte + 1]) << (8 * byte)
        end
        values[position] = word
    end
    return values
end

function read_le_u64(io, count)
    bytes = read(io, 8 * count)
    length(bytes) == 8 * count || error("truncated little-endian fixture")
    return decode_le_u64(bytes)
end

read_le_f64(io, count) = reinterpret(Float64, read_le_u64(io, count))
read_le_i64(io, count) = reinterpret(Int64, read_le_u64(io, count))

function read_inputs(path)
    raw = read(path)
    io = IOBuffer(raw)
    left, right, matrices, rows = Int.(read_le_u64(io, 4))
    weights = reshape(read_le_f64(io, left * right * matrices),
                      left, right, matrices)
    inputs = reshape(read_le_f64(io, left * rows), left, rows)
    indices = read_le_i64(io, rows) .+ 1
    eof(io) || error("fixture has trailing data")
    all(index -> 1 <= index <= matrices, indices) || error("fixture index out of range")
    return raw, weights, inputs, indices
end

function forward!(outputs, weights, inputs, indices)
    for sample in eachindex(indices)
        @views mul!(outputs[:, sample], transpose(weights[:, :, indices[sample]]),
                    inputs[:, sample])
    end
    return sum(abs2, outputs)
end

function backward!(gradient, outputs, inputs, indices)
    fill!(gradient, 0.0)
    for sample in eachindex(indices)
        @views BLAS.ger!(2.0, inputs[:, sample], outputs[:, sample],
                         gradient[:, :, indices[sample]])
    end
end

function execute_protocol!(outputs, gradient, weights, inputs, indices, sample_count)
    sample_count > 0 || error("SAMPLES must be positive")
    warmup_iterations = 0
    validation_runs = 0
    timing_runs = 0

    # Warmup and checked readback are distinct untimed executions.
    forward!(outputs, weights, inputs, indices)
    backward!(gradient, outputs, inputs, indices)
    warmup_iterations += 1

    validation_loss = forward!(outputs, weights, inputs, indices)
    backward!(gradient, outputs, inputs, indices)
    validation_runs += 1
    validation_outputs = copy(outputs)
    validation_gradient = copy(gradient)

    samples = NamedTuple[]
    for _ in 1:sample_count
        start = time_ns()
        forward!(outputs, weights, inputs, indices)
        middle = time_ns()
        backward!(gradient, outputs, inputs, indices)
        stop = time_ns()
        timing_runs += 1
        push!(samples, (forward_ns=middle - start, backward_ns=stop - middle))
    end
    return (samples=samples, validation_loss=validation_loss,
            validation_outputs=validation_outputs,
            validation_gradient=validation_gradient,
            warmup_iterations=warmup_iterations,
            validation_runs=validation_runs, timing_runs=timing_runs,
            timed_readbacks=0)
end

function affinity()
    for line in eachline("/proc/self/status")
        startswith(line, "Cpus_allowed_list:") && return strip(split(line, ':', limit=2)[2])
    end
    return "unknown"
end

function json_string(value)
    escaped = replace(string(value), "\\" => "\\\\", "\"" => "\\\"",
                      "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * escaped * "\""
end

function print_array(values)
    print("[")
    for (position, value) in enumerate(values)
        position > 1 && print(",")
        print(value)
    end
    print("]")
end

function run(path, sample_count)
    sample_count > 0 || error("SAMPLES must be positive")
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Julia thread budget is not one")
    BLAS.get_num_threads() == 1 || error("BLAS thread budget is not one")
    raw, weights, inputs, indices = read_inputs(path)
    outputs = Matrix{Float64}(undef, size(weights, 2), length(indices))
    gradient = similar(weights)

    execution = execute_protocol!(outputs, gradient, weights, inputs, indices,
                                  sample_count)

    print("{\"rows\":", length(indices))
    print(",\"fixture_sha256\":", json_string(bytes2hex(sha256(raw))))
    print(",\"shape\":{\"l\":", size(weights, 1),
          ",\"r\":", size(weights, 2), ",\"g\":", size(weights, 3),
          ",\"rows\":", length(indices), "}")
    print(",\"environment\":{")
    print("\"julia\":", json_string(VERSION))
    print(",\"julia_executable\":",
          json_string(joinpath(Sys.BINDIR, Base.julia_exename())))
    print(",\"affinity\":", json_string(affinity()))
    print(",\"julia_threads\":", Threads.nthreads())
    print(",\"blas_threads\":", BLAS.get_num_threads())
    print(",\"blas_config\":", json_string(BLAS.get_config()))
    print(",\"OPENBLAS_NUM_THREADS\":", json_string(get(ENV, "OPENBLAS_NUM_THREADS", "")))
    print(",\"fixture_endian\":\"little\"")
    print("},\"measurements\":{\"julia_blas\":{")
    print("\"samples\":[")
    for (position, sample) in enumerate(execution.samples)
        position > 1 && print(",")
        print("{\"forward_ns\":", sample.forward_ns,
              ",\"backward_ns\":", sample.backward_ns, "}")
    end
    print("],\"warmup_iterations\":", execution.warmup_iterations,
          ",\"validation_runs\":", execution.validation_runs,
          ",\"timing_runs\":", execution.timing_runs,
          ",\"timed_readbacks\":", execution.timed_readbacks,
          ",\"first\":{\"y\":")
    print_array(vec(execution.validation_outputs))
    print(",\"loss\":", execution.validation_loss, ",\"gradient\":")
    print_array(vec(execution.validation_gradient))
    println("}}}}")
end

if ARGS == ["--test-endian"]
    bytes = UInt8[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
    only(decode_le_u64(bytes)) == 0x0102030405060708 || error("bad u64 decode")
    only(reinterpret(Float64, decode_le_u64(UInt8[0x00, 0x00, 0x00, 0x00,
                                                   0x00, 0x00, 0xf0, 0x3f]))) == 1.0 ||
        error("bad f64 decode")
    println("little-endian decoder ok")
elseif ARGS == ["--test-protocol"]
    weights = reshape([2.0, 3.0], 2, 1, 1)
    inputs = reshape([4.0, 5.0], 2, 1)
    indices = Int64[1]
    outputs = Matrix{Float64}(undef, 1, 1)
    gradient = similar(weights)
    execution = execute_protocol!(outputs, gradient, weights, inputs, indices, 3)
    execution.warmup_iterations == 1 || error("wrong warmup execution count")
    execution.validation_runs == 1 || error("wrong validation execution count")
    execution.timing_runs == 3 || error("wrong timing execution count")
    execution.timed_readbacks == 0 || error("timed readback occurred")
    length(execution.samples) == 3 || error("wrong sample count")
    execution.validation_outputs == reshape([23.0], 1, 1) ||
        error("validation output mismatch")
    execution.validation_loss == 529.0 || error("validation loss mismatch")
    execution.validation_gradient == reshape([184.0, 230.0], 2, 1, 1) ||
        error("validation gradient mismatch")
    println("protocol execution counts ok")
else
    length(ARGS) == 2 || error("usage: julia_compare.jl FIXTURE SAMPLES")
    run(ARGS[1], parse(Int, ARGS[2]))
end
