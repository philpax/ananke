# Share settings between services

Use `extends` when several services have most of their settings in common. A service takes every setting it does not have itself from the one it names:

```toml
[[service]]
name = "gemma-4-31b"
template = "llama-cpp"
port = 8200
model = "/srv/models/gemma-4-31B.gguf"
context = 131072
flash_attn = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"

[service.sampling]
temperature = 0.7
top_p = 0.95

[[service]]
name = "gemma-4-12b"
template = "llama-cpp"
extends = "gemma-4-31b"
port = 8201
model = "/srv/models/gemma-4-12B.gguf"

[service.sampling]
temperature = 0.3
```

`gemma-4-12b` gets the context, flash attention, and cache types of `gemma-4-31b`, and its `top_p`.

- The service named in `extends` is a real service, so it needs everything a service needs, including a `port` and a `model`. There are no abstract ones.
- Each service needs its own `name`, `template`, and `port`. The two templates have to match.
- A service can extend one that extends another.

Settings combine like this:

| Setting | Result |
| --- | --- |
| A single value or a list | The service's own replaces the inherited one. |
| `extra_args_append` | Added after the inherited arguments. |
| `sampling`, `estimation`, `devices`, `health`, `filters`, `allocation`, `container` | Combined field by field. |
| `env`, `metadata`, and the maps in `filters` and `container` | Combined key by key. |
| `auto_restart`, `runtime`, `tracking`, `openai_proxy`, `devices.placement_override` | Replaced as a whole. |
| `migrate_from` | Not inherited. |

For values that every service should have, use [`[defaults]`](../reference/configuration.md#defaults) instead.
