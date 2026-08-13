# GLM-4 Voice

Production sidecar for GLM-4 Voice token generation. Set
`GLM4_VOICE_SOURCE_ROOT` to the source checkout pinned at
`eb00ce9142e8d98b0ed7c57cd47e0d6d5dce9a1a`. The installer validates the source
shape and pins Transformers 4.44.1. It intentionally does not install the full
Workspace stack because that stack requires newer Transformers.

```bash
GLM4_VOICE_SOURCE_ROOT=/path/to/GLM-4-Voice \
  environments/profiles/glm4/install.sh /absolute/path/to/python
```
