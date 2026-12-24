# Rename or replace a service

ananke files a service's logs, request history, and restarts under its name. To keep them when the name changes, tell ananke what the old name was.

## Rename a service

1. Stop the daemon. This matters: a running daemon treats a renamed service as a new one, and the old history can then no longer be moved.

2. Change `name`, and add `migrate_from` with the old name:

   ```toml
   [[service]]
   name = "gemma-4-31b"
   migrate_from = "gemma"
   template = "llama-cpp"
   port = 8200
   model = "/srv/models/gemma-4-31B.gguf"
   context = 32768
   ```

3. Start the daemon. It logs `migrated service`, and the history is under the new name:

   ```sh
   anankectl logs gemma-4-31b
   ```

You can now remove `migrate_from`. Clients have to use the new name as the `model` in their requests.

If the new name already has a history, ananke keeps that one and hides the old one. It does not combine them.

## Replace the model behind a name

Keep `name`, change `model`, and run `anankectl restart <name>`. The history continues, and clients need no change.
