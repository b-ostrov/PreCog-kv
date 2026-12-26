// Native Apple Silicon Dormant-ANE Sidecar Runner, MLComputePlan Verifier & IOSurface+Seqlock Bridge.
// Build: swiftc -O -import-objc-header seqlock.h ane_bridge.swift -framework CoreML -framework IOSurface -framework Foundation -o ane_bridge
import CoreML
import Foundation
import IOSurface

// MARK: - Helpers
func nowNs() -> UInt64 {
    DispatchTime.now().uptimeNanoseconds
}

func percentile(_ sorted: [Double], _ p: Double) -> Double {
    guard !sorted.isEmpty else { return 0.0 }
    let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * p)))
    return sorted[idx]
}

func computeUnit(from str: String) -> MLComputeUnits {
    switch str.lowercased() {
    case "ane", "cpu_and_ne": return .cpuAndNeuralEngine
    case "gpu", "cpu_and_gpu": return .cpuAndGPU
    case "cpu", "cpu_only": return .cpuOnly
    case "all": return .all
    default: return .cpuAndNeuralEngine
    }
}

func compileModelIfNeeded(_ path: String) throws -> URL {
    let url = URL(fileURLWithPath: path)
    if url.pathExtension == "mlmodelc" {
        return url
    }
    let cacheDir = URL(fileURLWithPath: "/tmp/precog_ane_compiled", isDirectory: true)
    try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
    let stem = url.deletingPathExtension().lastPathComponent
    let dest = cacheDir.appendingPathComponent("\(stem).mlmodelc")
    if FileManager.default.fileExists(atPath: dest.path) {
        let srcMod = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? Date.distantFuture
        let dstMod = (try? dest.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? Date.distantPast
        if dstMod >= srcMod {
            return dest
        }
        try? FileManager.default.removeItem(at: dest)
    }
    let compiled = try MLModel.compileModel(at: url)
    try? FileManager.default.removeItem(at: dest)
    try FileManager.default.copyItem(at: compiled, to: dest)
    try? FileManager.default.removeItem(at: compiled)
    return dest
}

// MARK: - 1. MLComputePlan Op-Placement Verification
func inspectComputePlan(compiledURL: URL, unitName: String, strictANE: Bool) async throws -> [String: Any] {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = computeUnit(from: unitName)
    let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: cfg)

    var aneOps = 0
    var gpuOps = 0
    var cpuOps = 0
    var otherOps = 0
    var fallbackDetails: [String] = []

    if case let .program(program) = plan.modelStructure {
        if let mainFn = program.functions["main"] {
            for op in mainFn.block.operations {
                // Skip compile-time const / constexpr weight declarations
                if op.operatorName == "const" || op.operatorName.hasPrefix("constexpr_") { continue }
                guard let usage = plan.deviceUsage(for: op) else {
                    otherOps += 1
                    continue
                }
                switch usage.preferred {
                case .neuralEngine:
                    aneOps += 1
                case .gpu:
                    gpuOps += 1
                    if fallbackDetails.count < 15 {
                        fallbackDetails.append("GPU:\(op.operatorName)")
                    }
                case .cpu:
                    cpuOps += 1
                    if fallbackDetails.count < 15 {
                        fallbackDetails.append("CPU:\(op.operatorName)")
                    }
                @unknown default:
                    otherOps += 1
                }
            }
        }
    }

    let total = aneOps + gpuOps + cpuOps + otherOps
    let pctANE = total > 0 ? (Double(aneOps) * 100.0 / Double(total)) : 0.0
    let result: [String: Any] = [
        "model": compiledURL.lastPathComponent,
        "compute_units": unitName,
        "total_ops": total,
        "ane_ops": aneOps,
        "gpu_ops": gpuOps,
        "cpu_ops": cpuOps,
        "other_ops": otherOps,
        "ane_pct": round(pctANE * 100.0) / 100.0,
        "fallbacks": fallbackDetails,
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
    print(String(data: jsonData, encoding: .utf8)!)
    if strictANE && (gpuOps > 0 || cpuOps > 0 || total == 0) {
        fputs("FAIL: strict-ane violated (\(aneOps)/\(total) ANE, gpu=\(gpuOps), cpu=\(cpuOps))\n", stderr)
        exit(2)
    }
    return result
}

// MARK: - 2. Zero-Copy Page-Aligned IOSurface Stride-Aware Allocation
struct SurfaceTensor {
    let name: String
    let shape: [Int]
    let rows: Int
    let cols: Int
    let bytesPerRow: Int
    let surface: IOSurfaceRef
    let multiArray: MLMultiArray
}

func makeIOSurfaceTensor(name: String, shape: [Int]) throws -> SurfaceTensor {
    // Flatten leading dims into rows, keep last dim as cols (FP16 = 2 bytes/elem)
    let cols = shape.last ?? 1
    let rows = max(1, shape.dropLast().reduce(1, *))
    let rawBytesPerRow = cols * 2
    // Explicit 64-byte row alignment (Apple Silicon ANE/IOSurface DMA requirement)
    let alignedBytesPerRow = ((rawBytesPerRow + 63) / 64) * 64
    let allocSize = max(4096, ((rows * alignedBytesPerRow + 4095) / 4096) * 4096)

    let props: [CFString: Any] = [
        kIOSurfaceWidth: cols,
        kIOSurfaceHeight: rows,
        kIOSurfaceBytesPerElement: 2,
        kIOSurfaceBytesPerRow: alignedBytesPerRow,
        kIOSurfaceAllocSize: allocSize,
        kIOSurfacePixelFormat: Int(kCVPixelFormatType_OneComponent16Half),
    ]
    guard let surf = IOSurfaceCreate(props as CFDictionary) else {
        throw NSError(domain: "IOSurface", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate IOSurface for \(name)"])
    }

    // Query ACTUAL kernel-assigned stride (never assume packed contiguous rows!)
    let actualBPR = IOSurfaceGetBytesPerRow(surf)
    let rowStrideElems = actualBPR / 2
    assert(actualBPR >= cols * 2 && actualBPR % 2 == 0, "Invalid IOSurface stride \(actualBPR) for cols=\(cols)")

    // Build MLMultiArray strides respecting actualBPR!
    var strides = Array(repeating: 1, count: shape.count)
    if shape.count >= 2 {
        strides[shape.count - 1] = 1
        strides[shape.count - 2] = rowStrideElems
        var acc = rowStrideElems * shape[shape.count - 2]
        for i in stride(from: shape.count - 3, through: 0, by: -1) {
            strides[i] = acc
            acc *= shape[i]
        }
    }

    // Fill deterministic non-zero FP16 pattern respecting row stride
    IOSurfaceLock(surf, [], nil)
    let basePtr = IOSurfaceGetBaseAddress(surf)
    for r in 0..<rows {
        let rowPtr = basePtr.advanced(by: r * actualBPR).assumingMemoryBound(to: UInt16.self)
        for c in 0..<cols {
            // Small FP16 values (~0.125 = 0x3000)
            rowPtr[c] = 0x3000
        }
    }
    IOSurfaceUnlock(surf, [], nil)

    // Create zero-copy MLMultiArray directly over IOSurface memory (with explicit strides!)
    let ptr = IOSurfaceGetBaseAddress(surf)
    let nsShape = shape.map { NSNumber(value: $0) }
    let nsStrides = strides.map { NSNumber(value: $0) }
    let arr = try MLMultiArray(
        dataPointer: ptr,
        shape: nsShape,
        dataType: .float16,
        strides: nsStrides,
        deallocator: nil
    )
    return SurfaceTensor(name: name, shape: shape, rows: rows, cols: cols, bytesPerRow: actualBPR, surface: surf, multiArray: arr)
}

func buildInputProvider(model: MLModel) throws -> (MLFeatureProvider, [SurfaceTensor]) {
    var dict: [String: MLFeatureValue] = [:]
    var tensors: [SurfaceTensor] = []
    for (name, desc) in model.modelDescription.inputDescriptionsByName {
        guard let mc = desc.multiArrayConstraint else { continue }
        let shape = mc.shape.map { $0.intValue }
        let st = try makeIOSurfaceTensor(name: name, shape: shape)
        tensors.append(st)
        dict[name] = MLFeatureValue(multiArray: st.multiArray)
    }
    return (try MLDictionaryFeatureProvider(dictionary: dict), tensors)
}

// MARK: - 3. Latency Benchmark (ANE vs GPU vs CPU) + Stride + Seqlock Test
func runBench(compiledURL: URL, unitName: String, warmup: Int, iters: Int) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = computeUnit(from: unitName)
    let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
    let (provider, surfaces) = try buildInputProvider(model: model)

    // Allocate 4 KiB page-aligned seqlock page
    var rawPage: UnsafeMutableRawPointer? = nil
    guard posix_memalign(&rawPage, 4096, MemoryLayout<PrecogSeqlockPage>.size) == 0, let pagePtr = rawPage else {
        throw NSError(domain: "Seqlock", code: -1)
    }
    defer { free(pagePtr) }
    memset(pagePtr, 0, MemoryLayout<PrecogSeqlockPage>.size)
    let seqPage = pagePtr.assumingMemoryBound(to: PrecogSeqlockPage.self)

    // Warmup
    for _ in 0..<warmup {
        _ = try model.prediction(from: provider)
    }

    var latenciesMs: [Double] = []
    latenciesMs.reserveCapacity(iters)

    for i in 0..<iters {
        let t0 = nowNs()
        let out = try model.prediction(from: provider)
        // Publish through atomic 4 KiB seqlock (zero fence stall)
        precog_seqlock_write_begin(seqPage)
        seqPage.pointee.publish_timestamp_ns = nowNs()
        seqPage.pointee.route_id = 1
        seqPage.pointee.reasoning_budget = 0
        seqPage.pointee.p_none = 0.94
        seqPage.pointee.active_surface_slot = UInt32(i & 1)
        seqPage.pointee.frames_published = UInt64(i + 1)
        if let first = surfaces.first {
            seqPage.pointee.k_bytes_per_row = UInt32(first.bytesPerRow)
        }
        precog_seqlock_write_end(seqPage)
        let dtMs = Double(nowNs() - t0) / 1_000_000.0
        _ = out
        latenciesMs.append(dtMs)
    }

    // Verify stride alignment unit test on non-power-of-two width (e.g. cols=13 -> actualBPR=64)
    let oddSurf = try makeIOSurfaceTensor(name: "stride_test_odd13", shape: [1, 16, 13])
    let strideCheckOK = (oddSurf.bytesPerRow >= 26) && (oddSurf.bytesPerRow % 64 == 0)

    latenciesMs.sort()
    let mean = latenciesMs.reduce(0.0, +) / Double(latenciesMs.count)
    let res: [String: Any] = [
        "model": compiledURL.lastPathComponent,
        "compute_units": unitName,
        "iters": iters,
        "p50_ms": round(percentile(latenciesMs, 0.50) * 1000.0) / 1000.0,
        "p90_ms": round(percentile(latenciesMs, 0.90) * 1000.0) / 1000.0,
        "p99_ms": round(percentile(latenciesMs, 0.99) * 1000.0) / 1000.0,
        "mean_ms": round(mean * 1000.0) / 1000.0,
        "iosurface_inputs": surfaces.map { ["name": $0.name, "shape": $0.shape, "bpr": $0.bytesPerRow] },
        "odd13_bpr": oddSurf.bytesPerRow,
        "stride_check_ok": strideCheckOK,
        "seqlock_frames": Int(seqPage.pointee.frames_published),
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: res, options: [.sortedKeys])
    print(String(data: jsonData, encoding: .utf8)!)
}

// MARK: - 4. Continuous Sidecar Stress Loop (for ABBA Metal GPU Contention Test)
func runSidecarLoop(compiledURL: URL, durationSec: Double) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
    let (provider, surfaces) = try buildInputProvider(model: model)

    var rawPage: UnsafeMutableRawPointer? = nil
    guard posix_memalign(&rawPage, 4096, MemoryLayout<PrecogSeqlockPage>.size) == 0, let pagePtr = rawPage else {
        throw NSError(domain: "Seqlock", code: -1)
    }
    defer { free(pagePtr) }
    memset(pagePtr, 0, MemoryLayout<PrecogSeqlockPage>.size)
    let seqPage = pagePtr.assumingMemoryBound(to: PrecogSeqlockPage.self)

    // Warmup
    for _ in 0..<10 { _ = try model.prediction(from: provider) }

    // Concurrent lock-free reader thread verifying zero torn reads across the 4 KiB seqlock
    var stopFlag = false
    var readerReads: UInt64 = 0
    var readerRetries: UInt64 = 0
    let readerDone = DispatchSemaphore(value: 0)
    DispatchQueue.global(qos: .userInteractive).async {
        while !stopFlag {
            let s0 = precog_seqlock_read_begin(seqPage)
            let frames = seqPage.pointee.frames_published
            let pNone = seqPage.pointee.p_none
            if precog_seqlock_read_retry(seqPage, s0) != 0 {
                readerRetries += 1
            } else {
                if frames > 0 && pNone > 0.0 {
                    readerReads += 1
                }
            }
            usleep(200) // ~5 kHz reader polling (simulates Metal decode token steps)
        }
        readerDone.signal()
    }

    let tStart = nowNs()
    let endNs = tStart + UInt64(durationSec * 1_000_000_000.0)
    var count: UInt64 = 0
    while nowNs() < endNs {
        _ = try model.prediction(from: provider)
        precog_seqlock_write_begin(seqPage)
        count += 1
        seqPage.pointee.publish_timestamp_ns = nowNs()
        seqPage.pointee.p_none = 0.95
        seqPage.pointee.frames_published = count
        if let first = surfaces.first {
            seqPage.pointee.k_bytes_per_row = UInt32(first.bytesPerRow)
        }
        precog_seqlock_write_end(seqPage)
    }
    let elapsedSec = Double(nowNs() - tStart) / 1_000_000_000.0
    stopFlag = true
    readerDone.wait()

    let res: [String: Any] = [
        "mode": "sidecar-loop",
        "model": compiledURL.lastPathComponent,
        "duration_s": round(elapsedSec * 1000.0) / 1000.0,
        "ane_inferences": Int(count),
        "ane_hz": round((Double(count) / elapsedSec) * 10.0) / 10.0,
        "avg_ms": round((elapsedSec * 1000.0 / Double(max(1, count))) * 1000.0) / 1000.0,
        "seqlock_clean_reads": Int(readerReads),
        "seqlock_retries": Int(readerRetries),
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: res, options: [.sortedKeys])
    print(String(data: jsonData, encoding: .utf8)!)
}

// MARK: - 5. Full 32-Layer Pipelined ANE Chain (8x4L Decider + Steering Projector) Bench & Loop
func runChain(decDir: String, projPath: String, seqLen: Int, iters: Int, durationSec: Double) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine

    var stages: [MLModel] = []
    for s in 0..<8 {
        let l0 = s * 4
        let l1 = (s + 1) * 4
        let pkg = "\(decDir)/decider_v13_s\(s)_L\(l0)_\(l1)_T\(seqLen)_int8.mlpackage"
        let cUrl = try compileModelIfNeeded(pkg)
        stages.append(try MLModel(contentsOf: cUrl, configuration: cfg))
    }
    let projUrl = try compileModelIfNeeded(projPath)
    let projModel = try MLModel(contentsOf: projUrl, configuration: cfg)

    let (decProv, _) = try buildInputProvider(model: stages[0])
    let (projProv, _) = try buildInputProvider(model: projModel)

    // Pre-extract static valid_1d and attn_bias from decProv
    let validVal = decProv.featureValue(for: "valid_1d")!
    let biasVal = decProv.featureValue(for: "attn_bias")!
    let h0Val = decProv.featureValue(for: "h_in")!

    func runOnce() throws -> (Double, Double) {
        let t0 = nowNs()
        var curH = h0Val
        for st in stages {
            let p = try MLDictionaryFeatureProvider(dictionary: [
                "h_in": curH,
                "valid_1d": validVal,
                "attn_bias": biasVal,
            ])
            let out = try st.prediction(from: p)
            curH = out.featureValue(for: "h_out")!
        }
        let t1 = nowNs()
        _ = try projModel.prediction(from: projProv)
        let t2 = nowNs()
        return (Double(t1 - t0) / 1_000_000.0, Double(t2 - t1) / 1_000_000.0)
    }

    // Warmup
    for _ in 0..<2 { _ = try runOnce() }

    if durationSec > 0 {
        fputs("CHAIN_READY\n", stderr)
        fflush(stderr)
        let tStart = nowNs()
        let endNs = tStart + UInt64(durationSec * 1_000_000_000.0)
        var n = 0
        while nowNs() < endNs {
            _ = try runOnce()
            n += 1
        }
        let el = Double(nowNs() - tStart) / 1_000_000_000.0
        let res: [String: Any] = [
            "mode": "chain-loop",
            "seq_len": seqLen,
            "duration_s": round(el * 1000.0) / 1000.0,
            "full_pipelines": n,
            "avg_ms": round((el * 1000.0 / Double(max(1, n))) * 100.0) / 100.0,
        ]
        let jd = try JSONSerialization.data(withJSONObject: res, options: [.sortedKeys])
        print(String(data: jd, encoding: .utf8)!)
        return
    }

    var decMs: [Double] = []
    var projMs: [Double] = []
    var totMs: [Double] = []
    for _ in 0..<iters {
        let (d, p) = try runOnce()
        decMs.append(d); projMs.append(p); totMs.append(d + p)
    }
    decMs.sort(); projMs.sort(); totMs.sort()
    let res: [String: Any] = [
        "mode": "chain-bench",
        "seq_len": seqLen,
        "iters": iters,
        "decider_32L_p50_ms": round(percentile(decMs, 0.50) * 100.0) / 100.0,
        "decider_32L_p90_ms": round(percentile(decMs, 0.90) * 100.0) / 100.0,
        "projector_p50_ms": round(percentile(projMs, 0.50) * 1000.0) / 1000.0,
        "total_e2e_p50_ms": round(percentile(totMs, 0.50) * 100.0) / 100.0,
        "total_e2e_p90_ms": round(percentile(totMs, 0.90) * 100.0) / 100.0,
    ]
    let jd = try JSONSerialization.data(withJSONObject: res, options: [.sortedKeys])
    print(String(data: jd, encoding: .utf8)!)
}

// MARK: - 6. Persistent Single-Mac ANE Decider Pipe (stdin JSON -> stdout logits, 0 GPU ops)
func runDeciderPipe(decDir: String, seqLen: Int) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine

    var stages: [MLModel] = []
    for s in 0..<8 {
        let l0 = s * 4
        let l1 = (s + 1) * 4
        let pkg = "\(decDir)/decider_v13_s\(s)_L\(l0)_\(l1)_T\(seqLen)_int8.mlpackage"
        let cUrl = try compileModelIfNeeded(pkg)
        stages.append(try MLModel(contentsOf: cUrl, configuration: cfg))
    }

    let hArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen), 2560], dataType: .float16)
    let validArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen), 1], dataType: .float16)
    let biasArr = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: seqLen)], dataType: .float16)
    let f16One = Float16(1.0).bitPattern
    let f16Zero = Float16(0.0).bitPattern
    let f16Neg = Float16(-10000.0).bitPattern

    // Warmup 1 pass
    let warmProv = try MLDictionaryFeatureProvider(dictionary: [
        "h_in": MLFeatureValue(multiArray: hArr),
        "valid_1d": MLFeatureValue(multiArray: validArr),
        "attn_bias": MLFeatureValue(multiArray: biasArr),
    ])
    var curW: MLFeatureValue = MLFeatureValue(multiArray: hArr)
    for st in stages {
        let p = try MLDictionaryFeatureProvider(dictionary: [
            "h_in": curW,
            "valid_1d": warmProv.featureValue(for: "valid_1d")!,
            "attn_bias": warmProv.featureValue(for: "attn_bias")!,
        ])
        curW = (try st.prediction(from: p)).featureValue(for: "h_out")!
    }

    print("{\"ready\":true}")
    fflush(stdout)

    let hBytesExpected = seqLen * 2560 * 2
    while let line = readLine() {
        guard let reqData = line.data(using: .utf8),
              let req = try? JSONSerialization.jsonObject(with: reqData) as? [String: Any],
              let hPath = req["h_in_path"] as? String,
              let nReal = req["n_real"] as? Int,
              let nOpts = req["n_opts"] as? Int else {
            print("{\"error\":\"bad_request\"}")
            fflush(stdout)
            continue
        }
        let raw = try Data(contentsOf: URL(fileURLWithPath: hPath))
        if raw.count < hBytesExpected {
            print("{\"error\":\"short_h_in\"}")
            fflush(stdout)
            continue
        }
        raw.withUnsafeBytes { src in
            memcpy(hArr.dataPointer, src.baseAddress!, hBytesExpected)
        }
        let vPtr = validArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        let bPtr = biasArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        let clampedReal = max(1, min(seqLen, nReal))
        for t in 0..<seqLen {
            vPtr[t] = t < clampedReal ? f16One : f16Zero
            bPtr[t] = t < clampedReal ? f16Zero : f16Neg
        }

        let t0 = nowNs()
        var curH = MLFeatureValue(multiArray: hArr)
        let vVal = MLFeatureValue(multiArray: validArr)
        let bVal = MLFeatureValue(multiArray: biasArr)
        var lastLogits: MLMultiArray? = nil
        for (idx, st) in stages.enumerated() {
            let p = try MLDictionaryFeatureProvider(dictionary: [
                "h_in": curH,
                "valid_1d": vVal,
                "attn_bias": bVal,
            ])
            let out = try st.prediction(from: p)
            curH = out.featureValue(for: "h_out")!
            if idx == 7 {
                lastLogits = out.featureValue(for: "logits")?.multiArrayValue
            }
        }
        let decMs = Double(nowNs() - t0) / 1_000_000.0

        var outMulti: [[Double]] = []
        if let lg = lastLogits {
            let strideT = lg.strides[1].intValue
            let strideV = lg.strides[2].intValue
            let readouts: [[String: Int]]
            if let ro = req["readouts"] as? [[String: Int]], !ro.isEmpty {
                readouts = ro
            } else {
                readouts = [["idx": clampedReal - 1, "n_opts": nOpts]]
            }
            for item in readouts {
                let mIdx = max(0, min(seqLen - 1, item["idx"] ?? (clampedReal - 1)))
                let cnt = item["n_opts"] ?? nOpts
                var row: [Double] = []
                if lg.dataType == .float16 {
                    let p16 = lg.dataPointer.assumingMemoryBound(to: Float16.self)
                    for k in 0..<cnt { row.append(Double(p16[mIdx * strideT + k * strideV])) }
                } else {
                    let p32 = lg.dataPointer.assumingMemoryBound(to: Float.self)
                    for k in 0..<cnt { row.append(Double(p32[mIdx * strideT + k * strideV])) }
                }
                outMulti.append(row)
            }
        }
        let resp: [String: Any] = [
            "logits": outMulti.first ?? [],
            "multi_logits": outMulti,
            "decider_ane_ms": round(decMs * 100.0) / 100.0,
        ]
        let jd = try JSONSerialization.data(withJSONObject: resp, options: [.sortedKeys])
        print(String(data: jd, encoding: .utf8)!)
        fflush(stdout)
    }
}

// MARK: - CLI Entrypoint
let args = CommandLine.arguments
if args.count < 3 {
    fputs("""
    Usage:
      ane_bridge inspect <model.mlpackage|.mlmodelc> [--unit ane|gpu|cpu] [--strict-ane]
      ane_bridge bench <model.mlpackage|.mlmodelc> [--unit ane|gpu|cpu] [--warmup 20] [--iters 200]
      ane_bridge sidecar-loop <model.mlpackage|.mlmodelc> [--duration 15]
    \n
    """, stderr)
    exit(1)
}

let cmd = args[1]
let modelPath = args[2]
var unitName = "ane"
var strictANE = false
var warmup = 20
var iters = 200
var duration = 15.0
var projPathArg = ""
var seqLenArg = 256

var i = 3
while i < args.count {
    switch args[i] {
    case "--unit":
        if i + 1 < args.count { unitName = args[i + 1]; i += 1 }
    case "--strict-ane":
        strictANE = true
    case "--warmup":
        if i + 1 < args.count { warmup = Int(args[i + 1]) ?? 20; i += 1 }
    case "--iters":
        if i + 1 < args.count { iters = Int(args[i + 1]) ?? 200; i += 1 }
    case "--duration":
        if i + 1 < args.count { duration = Double(args[i + 1]) ?? 15.0; i += 1 }
    case "--proj":
        if i + 1 < args.count { projPathArg = args[i + 1]; i += 1 }
    case "--seq-len":
        if i + 1 < args.count { seqLenArg = Int(args[i + 1]) ?? 256; i += 1 }
    default:
        break
    }
    i += 1
}

let sem = DispatchSemaphore(value: 0)
Task {
    do {
        if cmd == "chain-bench" {
            try runChain(decDir: modelPath, projPath: projPathArg, seqLen: seqLenArg, iters: iters, durationSec: 0)
        } else if cmd == "chain-loop" {
            try runChain(decDir: modelPath, projPath: projPathArg, seqLen: seqLenArg, iters: 0, durationSec: duration)
        } else if cmd == "decider-pipe" {
            try runDeciderPipe(decDir: modelPath, seqLen: seqLenArg)
        } else {
            let compiled = try compileModelIfNeeded(modelPath)
            switch cmd {
            case "inspect":
                _ = try await inspectComputePlan(compiledURL: compiled, unitName: unitName, strictANE: strictANE)
            case "bench":
                try runBench(compiledURL: compiled, unitName: unitName, warmup: warmup, iters: iters)
            case "sidecar-loop":
                try runSidecarLoop(compiledURL: compiled, durationSec: duration)
            default:
                fputs("Unknown command: \(cmd)\n", stderr)
                exit(1)
            }
        }
    } catch {
        fputs("ERROR: \(error)\n", stderr)
        exit(1)
    }
    sem.signal()
}
sem.wait()
