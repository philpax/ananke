# ananke and its alternatives

Several projects load models on demand behind one API. They differ mostly in how they decide what fits. This comparison is from 24 December 2026, when llama-swap was at version 286 and Large Model Proxy at 0.8.0. They may have changed since.

| | ananke | [llama-swap](https://github.com/mostlygeek/llama-swap) | [Large Model Proxy](https://github.com/perk11/large-model-proxy) | [Goldseam](https://github.com/avafloww/goldseam) |
| --- | --- | --- | --- | --- |
| How it knows what fits | Estimates GGUF models from the file; you declare the rest | You list what can run together, or declare what each model needs | You declare what each service needs | You declare what each model needs |
| What it stops to make room | Idle services, least recently used first, with priorities | What your groups say, or the set of models with the lowest cost, which you assign | The least recently used service | Whatever your policy says |
| What it runs | llama.cpp, or any command | Any compatible server | Any command | A patched llama.cpp |
| Switching models | Loads the model again | Loads the model again | Loads the model again | Restores the conversation's state |
| Configuration | TOML | YAML | JSON with comments | TOML, and a policy in TypeScript |
| Platforms | Linux | Linux, macOS, and Windows | Linux | Linux with Docker |

## When to choose which

**ananke** suits you if you want to add a model to a file and have the daemon work out where it goes, across several GPUs and host memory. It is also a good fit if you want to see and control what is happening, through its dashboard, its command line, or its API. It has no authentication, runs only on Linux, and supports only NVIDIA GPUs.

**llama-swap** is the most widely used of the four. It supports more kinds of API than ananke, including images, audio, and Anthropic's, and it has API keys. By default it runs one model at a time. To run more, you can put them in groups, list the combinations that are allowed, or declare pools of memory and what each model takes from them. It does not measure memory or choose GPUs, so you have to know what each model needs.

**Large Model Proxy** treats memory as pools of numbers that you define, so it can also share out resources that ananke knows nothing about. It needs a figure for each service.

**Goldseam** saves a conversation's state when it unloads a model and restores it afterwards, so that a long conversation does not have to be processed again. ananke cannot do that. Its authors describe it as an early, specialised tool.
