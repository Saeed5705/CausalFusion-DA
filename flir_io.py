"""Path relocation for manifests prepared on another machine; never guess image pairs."""
from pathlib import Path

def local_path(root, value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('Image path must be a nonempty string')
    root=Path(root).expanduser()
    normalized=value.replace('\\','/')
    marker='flir_adas_v2/'
    at=normalized.lower().find(marker)
    if at>=0:
        # Preserve full relative subpath after the known dataset root, never match by basename.
        candidate=root/normalized[at+len(marker):]
    else:
        candidate=Path(normalized)
        if not candidate.is_absolute(): candidate=root/candidate
    if not candidate.is_file(): raise FileNotFoundError(str(candidate))
    candidate=candidate.resolve()
    try: candidate.relative_to(root.resolve())
    except ValueError: raise ValueError('Manifest path resolves outside the selected FLIR root')
    return candidate

def rows_from(raw):
    rows=raw.get('samples') if isinstance(raw,dict) else raw
    if not isinstance(rows,list) or not all(isinstance(r,dict) for r in rows):
        raise ValueError('Expected a JSON samples array or {samples: [...]}')
    return rows
