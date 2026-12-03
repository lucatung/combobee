# Agent Guidance

- **Diagrams**: See documents under `docs/diagrams/`.
- **Documentation**: Update relevant documentation. Write it in clear, natural, human-readable language.
- **Coding conventions**: Follow [`docs/style-guide.md#coding-conventions`](docs/style-guide.md#coding-conventions).
- **Continuous refactoring**: When adding or changing features, it's encouraged to improve existing code when you see obvious readability, architecture, or performance problems.
- **Commit messages**: Before committing, read and follow [`docs/style-guide.md#commit-messages`](docs/style-guide.md#commit-messages).
- **Format**: Format code with `cargo fmt`.
- **Validation**: Verify changes with `cargo test` and `cargo clippy`.
- **Debugging**: Prefer using debuggers such as `WinDbg`, `gdb` or `lldb` over inserting temporary print statements.
