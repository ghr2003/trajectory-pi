"""Single native scene assembly and immutable ReferenceBundle publication."""
from pathlib import Path
from .adapter import convert, ref
from .frontend import build_input_manifest


def convert_frontend(frontend, deployment, hints, semantic, output):
    manifest=build_input_manifest(frontend,deployment,hints)
    manifest['video_semantic_spec'] = ref(semantic)
    return convert(manifest,Path(output).resolve())
