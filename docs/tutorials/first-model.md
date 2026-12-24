# Serve your first model

In this tutorial, you install ananke, serve a small model with it, and watch it load and unload that model by itself. The model is a 640 MB download.

You need a Linux machine with an NVIDIA GPU and its driver, and `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) on your `PATH`. Check both first:

```bash
nvidia-smi
llama-server --version
```

## Install ananke

On the [releases page](https://github.com/philpax/ananke/releases), download the archive whose name ends in `x86_64-unknown-linux-gnu.zip`, or `aarch64-unknown-linux-gnu.zip` for an ARM machine. The `musl` archive does not work here, because it cannot detect GPUs. The archive holds two programs: `ananke`, the daemon, and `anankectl`, which controls it. Put both on your `PATH`:

```bash
unzip ananke-*.zip
install -Dt ~/.local/bin ananke-*/ananke ananke-*/anankectl
anankectl --version
```

If the shell cannot find `anankectl`, add `~/.local/bin` to your `PATH`.

## Download a model

ananke serves models in the GGUF format. This one is small enough for almost any GPU:

```bash
mkdir -p ~/models
curl -L -o ~/models/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

## Describe the service

Each model is a _service_ in ananke's config file. Create `~/.config/ananke/config.toml` with one service, and put your own home directory in `model`:

```toml
[[service]]
name = "qwen"
template = "llama-cpp"
port = 8200
model = "/home/you/models/Qwen3-0.6B-Q8_0.gguf"
context = 8192
```

There is no memory size to fill in. ananke reads the model file and works it out.

## Start the daemon

```bash
ananke
```

Leave it running and open a second terminal. Ask for the list of services:

```bash
anankectl services
```

```text
 NAME  STATE  LIFECYCLE  PRI  PORT  PID
 qwen  idle   on_demand   50  8200    —
```

The service is `idle`: ananke knows about the model, but has not loaded it.

## Send a request

```bash
anankectl chat qwen "Why is the sky blue?"
```

The answer takes a moment to begin, because this first request makes ananke start `llama-server` and load the model. Ask something else, and the answer begins at once.

Run `anankectl services` again. The state is now `running`, with a process ID.

Any program that can talk to the OpenAI API can use the model too. Give it the service's name as the model:

```bash
curl http://127.0.0.1:7070/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Look at the dashboard

Open `http://localhost:7071` in a browser. The overview shows how much memory each device has and which service is using it. Open the service to see its memory estimate, its logs, and its request history. You can chat with the model from here as well.

## Let the model unload

After 10 minutes without a request, ananke stops the model and frees its memory. To see that sooner, add a line to the service in the config file, and save it:

```toml
idle_timeout = "30s"
```

ananke picks up the change by itself. Send one more request, wait half a minute, and list the services again. `qwen` is back to `idle`, and the next request will load it again.

Press Ctrl-C in the first terminal to stop the daemon. It stops its services before it exits.

## Where to go next

- Add another `[[service]]` with its own name and port, and restart the daemon. Until then, a service that is already running [can become unreachable](../reference/configuration.md#reloading). When two models do not fit together, ananke unloads one to make room for the other. [Eviction, priorities, and lifecycles](../explanation/eviction.md) explains how it chooses.
- [Service settings](../reference/services.md) and [`llama-cpp` settings](../reference/llama-cpp.md) list everything a service can set.
- [Diagnose a failed start](../how-to/failed-start.md) helps when a model does not load.
