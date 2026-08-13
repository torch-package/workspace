# GLM-4 Voice

Production Workspace runtime for GLM-4 Voice token generation. Set
`GLM4_VOICE_SOURCE_ROOT` to the source checkout pinned at
`eb00ce9142e8d98b0ed7c57cd47e0d6d5dce9a1a`. The installer validates the source
shape, pins Transformers 4.44.1, and installs the complete Workspace job runtime
so GLM-4 tokenizer jobs run under the same verified prefix.

```bash
GLM4_VOICE_SOURCE_ROOT=/path/to/GLM-4-Voice \
  environments/profiles/glm4/install.sh /absolute/path/to/python
```
