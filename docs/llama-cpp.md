# Run PreCogKV with llama.cpp

## Choose a matched runtime and engine build

Use the [release matrix](../CHANGELOG.md) to choose a runtime tag, sender, receiver, and weight bundle. The examples below select runtime v1.3.0 and the Qwen3.8 v2.0 weights. The launcher templates default to the original v1.0 Qwen3.8 bundle, so set `PRECOG_BUNDLE` to your chosen bundle explicitly.

> [!IMPORTANT]
> The GitHub tags provide the Python runtime and source patch snapshots. They do not pin a publicly available llama.cpp base or contain the full engine revision used for the v1.3.0 benchmarks. The patches share base files and overlap. Use an existing compatible engine build to run the examples, or start a port with the [engine guide](engine-integration.md).

The receiver build needs `/internal/swat` for the runtime's prepare and generate operations and the K/V, indexer, and recurrent-state modes required by the chosen bundle. The sender build needs `/v1/decisions` and feature capture. The v1.3.0 benchmark path also uses shared-slot injection and GPU-sampled MTP.

If you already have a compatible llama.cpp source checkout, check a specific patch against that checkout before applying it. This example checks the legacy SWAT patch against the engine checkout. The Qwen4 patch also expects SWAT engine code and needs integration with the matching server changes.

```bash
git -C /path/to/llama.cpp apply --check \
  /path/to/precog-kv-llama/patches/llama-cpp-precog-kv.patch
```

Use the build flags for your engine revision and accelerator. For an already integrated build tree, the usual CMake target is `llama-server`.

## Install the runtime and extract embeddings

```bash
git clone --branch v1.3.0 https://github.com/b-ostrov/precog-kv-llama.git
cd precog-kv-llama
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . gguf

precog-kv extract-embd \
  --gguf /path/to/Qwen3.8-Flash-Next-Q4_K_XL.gguf \
  --out ./main_token_embd_f16.npy
```

Use the same receiver GGUF for serving and extracting embeddings. The sender and receiver GGUF files are separate from the Precog weights. A bundle can be a local directory or a Hugging Face repo ID.

## Start the proxy

### Single machine

Set `LLAMA_SERVER_BIN`, `MAIN_GGUF`, `DECIDER_GGUF`, `PRECOG_BUNDLE`, `MAIN_TOKEN_EMBD`, and `LLAMA_SWAT_DIR` in a copy of the [single-node example](../configs/single_node.env). Set `PRECOG_BUNDLE=B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38` for this example. The launcher starts the sender on port 8082, the receiver on port 8081, and the proxy on port 8095.

```bash
./configs/start_single_node.sh /path/to/precog-single.env
```

### Existing RPC/RDMA cluster

Start the engine cluster with both models configured. Set the router URL, model IDs, bundle, embeddings, and IPC directory in a copy of the [cluster example](../configs/cluster_rdma.env). Ensure the engine and runtime share the required IPC paths and use matching SWAT authorization.

```bash
./configs/start_cluster_rdma.sh /path/to/precog-cluster.env
```

### Optional Spark offload

With a compatible CUDA Decider and a CUDA-enabled PyTorch install, launch the [Spark daemon](../precog_kv/spark_mapper_daemon.py) on the machine hosting the Decider. The daemon's SWAT directory must match the CUDA Decider's IPC directory. Use the matching `--v3-bundle`, `--v3-embd`, and `--v3-dec-url` flags if serving v3.0.

```bash
python -m precog_kv.spark_mapper_daemon \
  --host <spark-private-ip> --port 18098 \
  --swat-dir /dev/shm/swat_spark \
  --v2-bundle B-ostrov/PreCogKV-v2.0-Decider4B-Qwen38 \
  --v2-embd /path/to/main_token_embd_f16.npy \
  --v2-dec-url http://127.0.0.1:8082
```

Set `PRECOG_SPARK_MAPPER_URL` to the daemon's base URL in the proxy environment. Set `PRECOG_SPARK_DECIDER_URL` to the base URL of the CUDA Decider when routing decisions directly to Spark. A Mapper offload can fall back to local mapping if the daemon is unavailable.

## Check the endpoints

```bash
precog-kv check --mode single
curl --fail --silent --show-error http://127.0.0.1:8095/v1/models
```

For a cluster, pass `--mode cluster` and the router and model arguments you configured. Use the model ID returned by `/v1/models` in the OpenAI-compatible client. The connectivity check verifies the basic endpoints. Use a representative steering turn and long eligible payload to verify SWAT insertion and fallback behavior.
