# PreCogKV Cluster Operations, `llama.cpp` Patches & Deployment

## 1. Topology & Services

- **M3 Ultra (`mu3` / `192.168.234.2`) — Hub & Main Orchestrator**
  - `system/com.cluster.m3-llama-hub` (`:8090`): runs `/Users/mu3-denis/llama-cluster/m3-llama-hub.sh` with `--models-max 4`, `LLAMA_SWAT_DIR=/Users/mu3-denis/llama-cluster/swat_live`.
  - Auto-loads on startup: `pplx-decider-flash-spark` (v1.2), `pplx-decider-flash-v1.3` (v1.3), `qwen4-35b-a3b-mtp`, and triggers `qwen3.8-flash-next-split-mtp` after 8s.
  - `system/com.cluster.m3-precogkv-uibridge` (`:18096`): PreCogKV v2 (`Qwen3.8` + `Decider v1.2`, `PRECOG_SPARK_DECIDER_URL=http://192.168.100.2:18092`, `PRECOG_SPARK_MAPPER_URL=http://192.168.100.2:18098`).
  - `system/com.cluster.m3-precogkv-v3-uibridge` (`:18097`): PreCogKV v3 (`Qwen4-35B` + `Decider v1.3`, `PRECOG_SPARK_DECIDER_URL=http://192.168.100.2:18093`, `PRECOG_SPARK_MAPPER_URL=http://192.168.100.2:18098`).
- **M2 Ultra (local Mac Studio) — Build Host & RPC Split Worker**
  - Builds `/Users/macstudio/llama.cpp-v060/build-rdma-macos`.
  - Hosts `m2-rpc:50052` (RDMA) for split 122B / 35B models.
- **DGX Spark GB10 (`denis-local@192.168.100.2`) — On-Spark CUDA Deciders & Mapper**
  - `precog-decider-v12.service` (`:18092`, `decider-flash-v1.2-q8_0.gguf`, `-np 1 -c 16384`)
  - `precog-decider-v13.service` (`:18093`, `pplx-decider-flash-v1.3-Q8_0.gguf`, `-np 8 -c 65536`)
  - `precog-spark-mapper.service` (`:18098`, `slots=['v3', 'v2']`, `pin_memory=True` UMA staging, `/dev/shm/swat_spark`, backed by `~/precog-spark/.swat_authorization.json`)
  - `llama-rpc-rdma.service`, `ace-node.service`, `ace-serve.service`

## 2. Critical `llama.cpp-v060` Patches Maintained Locally

1. **SWAT UI Bridge Intercept (`tools/server/server-context.cpp`)**:
   - Reads `$LLAMA_SWAT_DIR/.authorization.json` (`ui_enabled`, `ui_routes`, `ui_fail_open`) and forwards matching chat requests to `:18096` (v2) or `:18097` (v3) unless `X-SWAT-Bypass: 1` is present.
2. **Strict Per-Model Decider Pairing (`tools/server/server-models.cpp`)**:
   - Reads `ui_deciders` from `.authorization.json` + family fallback (`qwen4* -> v1.3`, `qwen3.8*/qwen3* -> v1.2`, no cross-family fallback).
   - Skips redundant router-side `auto_decider_effort` / `auto_decider_tools` when `precog_bridge_active && has_tools` (so PreCogKV v2/v3 decides once via Spark CUDA).
   - Keeps router-side `auto_decider_effort` active on plain chat without tools, strictly using the paired Decider.
3. **Universal `reasoning_effort` & `enable_thinking` Normalization**:
   - `common/chat.cpp` (`common_chat_template_direct_apply_impl`): maps unsupported effort strings (`medium -> high`, `xhigh -> high`, `none -> off`/strip) based on `tmpl.source()`, resolves `enable_thinking` vs `reasoning_effort` conflicts, and retries without `reasoning_effort` if an unfamiliar Jinja template raises a reasoning/thinking exception.
   - `tools/server/server-common.cpp`: keeps `enable_thinking` and `reasoning_effort` consistent on ingress.
   - `tools/server/server-models.cpp` (`GET /models/max-context` & `POST /models/config`): only reports `supports_reasoning_effort: true` for templates without `enable_thinking` that explicitly accept `'medium'` (e.g. `gpt-oss`), preventing the Web UI from writing invalid `{"reasoning_effort":"medium"}` overrides when users change `ctx_size`.
4. **Native C++ Compute Controller & Engine Planner (`tools/server/server-precog-planner.h`, B+C)**:
   - Hot-reloaded via `"native_planner"` in `$LLAMA_SWAT_DIR/.authorization.json` (zero restart to tune budgets/thresholds/Mapper opt-in).
   - Calls Spark CUDA Decider directly (`:18093` for Qwen4, `:18092` for Qwen3.8, `~70 ms`), falls back to paired local child Decider, runs parallel `std::async` warm-prefill on long suffixes (`>= 900` chars), applies safety guards (`p_none_low`, `math_after_tool`, `stall_1/2`), injects `X-SWAT-Bypass: 1` for native zero-Python SSE streaming, emits `X-PreCog-*` headers, and serves live telemetry at `GET /precog/stats`.
   - Deploy note on M3: whenever deploying a newly built `llama-server` or `libllama-server-impl.dylib` from M2 to M3, run `install_name_tool` to repoint `/opt/homebrew/opt/openssl@3/lib/lib{ssl,crypto}.3.dylib` to `@loader_path/lib{ssl,crypto}.3.dylib`, add `@executable_path` / `@loader_path` rpath, and ad-hoc `codesign --force -s -`.

## 3. Build & Atomic Deploy Procedure (`M2 -> M3`)

```bash
# 1. Build locally on M2
cmake --build /Users/macstudio/llama.cpp-v060/build-rdma-macos --target llama-server-impl llama-server -j

# 2. Atomic deploy (always deploy BOTH dylibs if common/ was touched!)
scp /Users/macstudio/llama.cpp-v060/build-rdma-macos/bin/libllama-common.0.6.0.dylib mu3:/Users/mu3-denis/llama-rpc/libllama-common.0.6.0.dylib.new
scp /Users/macstudio/llama.cpp-v060/build-rdma-macos/bin/libllama-server-impl.dylib mu3:/Users/mu3-denis/llama-rpc/libllama-server-impl.dylib.new
ssh mu3 'mv /Users/mu3-denis/llama-rpc/libllama-common.0.6.0.dylib.new /Users/mu3-denis/llama-rpc/libllama-common.0.6.0.dylib && \
  mv /Users/mu3-denis/llama-rpc/libllama-server-impl.dylib.new /Users/mu3-denis/llama-rpc/libllama-server-impl.dylib && \
  codesign --force -s - /Users/mu3-denis/llama-rpc/libllama-common.0.6.0.dylib /Users/mu3-denis/llama-rpc/libllama-server-impl.dylib'

# 3. Restart hub, wait for all 4 models loaded, then restart both bridges
ssh mu3 'sudo -n launchctl kickstart -k system/com.cluster.m3-llama-hub'
# ... poll http://127.0.0.1:8090/models until 4/4 loaded ...
ssh mu3 'sudo -n launchctl kickstart -k system/com.cluster.m3-precogkv-uibridge && sudo -n launchctl kickstart -k system/com.cluster.m3-precogkv-v3-uibridge'
```

## 4. Health & Routing Verification Checklist

- **Models loaded:** `curl -s http://192.168.234.2:8090/models` → all 4 default models `"loaded"`.
- **Bridges healthy:** `ssh mu3 'curl -s http://127.0.0.1:18096/health; echo; curl -s http://127.0.0.1:18097/health'` → both `main.ok=true`, `decider.ok=true`.
- **Spark services active:** `ssh denis-local@192.168.100.2 'systemctl --user is-active precog-decider-v12.service precog-decider-v13.service precog-spark-mapper.service'`.
- **Logs:**
  - Hub: `/var/log/cluster-m3-llama-hub.log`
  - Bridges: `/var/log/cluster-m3-precogkv-uibridge.log`, `/var/log/cluster-m3-precogkv-v3-uibridge.log`
  - Spark: `journalctl --user -u precog-decider-v13.service -n 30 --no-pager` (and `v12`, `precog-spark-mapper`).
- **Known pitfall:** `/Users/mu3-denis/llama-cluster/cluster-models-user-overrides.ini` is `root`-owned (written by LaunchDaemon). Use `sudo -n` if editing manually, and never delete the user's `ctx-size` override.
