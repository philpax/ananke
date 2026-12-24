# ananke

[![ananke screenshots](docs/ananke.png)](docs/media/)

ananke is a GPU/CPU-aware model proxy daemon for Linux. It serves many LLMs and other AI tools, such as ComfyUI, from one machine and behind one OpenAI-compatible API. It starts a model when a request for it arrives, stops it when it goes idle, and makes room when memory runs out.

You do not have to tell it how big a GGUF model is. It reads the file, works out how much memory serving it takes, and decides which GPUs it goes on.

**[Read the documentation](https://philpax.github.io/ananke/)**, or start with the quick start below.

## Install

You need Linux, the NVIDIA driver, and `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) on your `PATH`. Without the driver, ananke only uses the CPU.

Download a `gnu` archive from the [releases page](https://github.com/philpax/ananke/releases), as the `musl` one cannot detect GPUs, and put `ananke` and `anankectl` on your `PATH`. On NixOS, [use the flake's module](docs/how-to/nixos.md).

### Building from source

This needs `cargo` and `npm`:

```bash
git clone https://github.com/philpax/ananke.git
cd ananke
cargo build --release
```

The binaries are in `target/release`.

## Quick start

Create `~/.config/ananke/config.toml` with one service:

```toml
[[service]]
name = "my-model"
template = "llama-cpp"
port = 8200
model = "/path/to/model.gguf"
context = 8192
```

Start the daemon:

```bash
ananke
```

Then open the web dashboard at `http://localhost:7071`, or talk to the model from a terminal:

```bash
anankectl chat my-model
```

Any OpenAI-compatible client works too:

```bash
curl http://127.0.0.1:7070/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "my-model", "messages": [{"role": "user", "content": "Hello!"}]}'
```

The first request loads the model. After 10 minutes without one, ananke unloads it again.

## Documentation

- **Tutorial**: [Serve your first model](docs/tutorials/first-model.md).
- **How-to guides**: [run a service in a container](docs/how-to/containers.md), [install on NixOS](docs/how-to/nixos.md), [fit a large MoE model](docs/how-to/moe-offload.md), [share settings between services](docs/how-to/share-settings.md), [rename or replace a service](docs/how-to/rename-service.md), and [diagnose a failed start](docs/how-to/failed-start.md).
- **Reference**: [the config file](docs/reference/configuration.md) and its [service](docs/reference/services.md), [`llama-cpp`](docs/reference/llama-cpp.md), [`command`](docs/reference/command.md), [container](docs/reference/containers.md), and [auto-restart](docs/reference/auto-restart.md) settings, [the API](docs/reference/api.md), and [`anankectl`](docs/reference/anankectl.md).
- **Explanation**: [the memory model](docs/explanation/memory-model.md), [eviction, priorities, and lifecycles](docs/explanation/eviction.md), [auto-restart](docs/explanation/auto-restart.md), [how ananke manages containers](docs/explanation/containers.md), and [how it compares with its alternatives](docs/explanation/comparison.md).

[CONTRIBUTING.md](CONTRIBUTING.md) covers working on ananke itself.
