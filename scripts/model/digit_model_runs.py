"""Manage saved Digit Recognizer runs and read older artifact layouts.

Normal runs live in data/runs/<run_id>; raw inputs and multi-run comparisons
remain shared. Readers adapt paths in memory without rewriting saved records.
Writers create run metadata and can enrich an existing accuracy-selected output.
"""
import json
from pathlib import Path

import torch

from scripts.dataset.digit_dataset_config import PROJECT_ROOT


def run_directory(run_id, root=PROJECT_ROOT):
    """Return the canonical folder path for one run without creating it.

    run_id:
        Nonempty string containing one directory name. Dot paths and the
        reserved names unassigned and experiments raise ValueError.

    root:
        Project root containing data/runs; defaults to PROJECT_ROOT.

    Returns:
        Path to root/data/runs/<run_id>, whether or not it exists.
    """
    if not run_id or Path(run_id).name != run_id or run_id in {'.', '..', 'unassigned', 'experiments'}:
        raise ValueError('A run ID must be one directory name')
    return Path(root) / 'data/runs' / run_id


def allocate_run(run_id, root=PROJECT_ROOT):
    """Create a fresh run folder and its initial README.

    run_id:
        Run directory name accepted by run_directory.

    root:
        Project root containing data/runs; defaults to PROJECT_ROOT.

    Returns:
        (checkpoint_path, output_path) as Paths inside the new folder.
        Only the folder and README are created; neither tensor file is saved.
        An existing run folder raises FileExistsError, even if it is empty.
    """
    directory = run_directory(run_id, root)
    directory.mkdir(parents=True, exist_ok=False)
    write_run_readme(directory, status='allocated')
    return directory / 'checkpoint.pt', directory / 'output.pt'


def validation_path(path):
    """Select a run folder's validation output or pass through a file path.

    path:
        Run folder or output file. For an existing folder, prefer output.pt;
        use validation.pt only when output.pt is absent and validation.pt is
        a file. Reject paths named unassigned or experiments, and paths whose
        immediate parent has either name, with ValueError.

    Returns:
        Selected Path. Other paths pass through unchanged, including missing
        paths; the returned output file is not guaranteed to exist.
    """
    path = Path(path)
    if path.name in {'unassigned', 'experiments'} or path.parent.name in {'unassigned', 'experiments'}:
        raise ValueError('This is a reserved container, not a run')
    if path.is_dir():
        output = path / 'output.pt'
        legacy = path / 'validation.pt'
        return legacy if not output.exists() and legacy.is_file() else output
    return path


def current_experiment_path(path, root=PROJECT_ROOT):
    """Translate supported older scratch and experiment folder prefixes.

    path:
        Path whose data/tmp, data/temp, or temp prefix maps to root/tmp,
        or whose data/experiments prefix maps to root/data/runs/experiments.
        Absolute paths must use the old prefix beneath root; relative paths
        are matched directly against the old prefix.

    root:
        Project root used for matching absolute paths and building translated
        paths; defaults to PROJECT_ROOT.

    Returns:
        Translated Path with the remaining suffix preserved, or the original
        Path if no prefix matches. Does not check existence or move files.
    """
    path, root = Path(path), Path(root)
    for old, new in (('data/tmp', 'tmp'), ('data/temp', 'tmp'), ('temp', 'tmp'),
                     ('data/experiments', 'data/runs/experiments')):
        prefix = root / old if path.is_absolute() else Path(old)
        try:
            relative = path.relative_to(prefix)
        except ValueError:
            continue
        return root / new / relative
    return path


def load_run(path, root=PROJECT_ROOT):
    """Load a saved validation record and adapt its paths in memory.

    - Translate supported older folder prefixes, then select the output file
      with validation_path. Load tensors on the CPU with weights_only=True.
    - Prefer an existing adjacent checkpoint: replace the _output.pt suffix
      with .pt for highest_validation_accuracy records; otherwise use
      checkpoint.pt. If that candidate is missing and the output is named
      validation.pt, try best.pt.
    - If no adjacent checkpoint exists, translate a truthy saved
      checkpoint_path without checking that the translated file exists.
    - Translate truthy sweep_directory, scratch_directory, and experiment_group
      entries, and default a missing model_config to {'model_name': 'lenet'}.

    path:
        Saved output file or run folder, including supported older paths.

    root:
        Project root for compatibility path translation; defaults to PROJECT_ROOT.

    Returns:
        A shallow dictionary copy of the loaded record with the adaptations
        above. Does not rewrite the source file or load checkpoint weights.
        Missing files and torch.load errors propagate to the caller.
    """
    path = validation_path(current_experiment_path(path, root))
    saved = torch.load(path, map_location='cpu', weights_only=True)
    saved = dict(saved)
    if saved.get('checkpoint_selection') == 'highest_validation_accuracy':
        adjacent = path.with_name(path.name.removesuffix('_output.pt') + '.pt').resolve()
    else:
        adjacent = path.resolve().parent / 'checkpoint.pt'
    if not adjacent.is_file() and path.name == 'validation.pt':
        adjacent = path.resolve().parent / 'best.pt'
    if adjacent.is_file():
        saved['checkpoint_path'] = str(adjacent)
    elif saved.get('checkpoint_path'):
        saved['checkpoint_path'] = str(current_experiment_path(saved['checkpoint_path'], root))
    for key in ('sweep_directory', 'scratch_directory', 'experiment_group'):
        if saved.get(key):
            saved[key] = str(current_experiment_path(saved[key], root))
    saved.setdefault('model_config', {'model_name': 'lenet'})
    return saved


def iter_validation_paths(root=PROJECT_ROOT):
    """Yield saved output paths once per run, with canonical records first.

    root:
        Project root to search; defaults to PROJECT_ROOT. Search sorted
        data/runs/*/output.pt paths, then sorted data/validation_outputs/*.pt
        paths. Skip records directly inside unassigned or experiments.

    Yields:
        The first Path for each identity: its loaded run_id when present,
        otherwise its resolved file path. Canonical records take precedence
        over legacy files sharing a run_id. Each candidate is read by load_run
        during iteration; load errors propagate. Does not search validation.pt
        aliases or nested experiment folders.
    """
    root = Path(root)
    seen = set()
    paths = [*sorted(root.glob('data/runs/*/output.pt')),
             *sorted(root.glob('data/validation_outputs/*.pt'))]
    for path in paths:
        if path.parent.name in {'unassigned', 'experiments'}:
            continue
        saved = load_run(path, root=root)
        identity = saved.get('run_id', str(path.resolve()))
        if identity not in seen:
            seen.add(identity)
            yield path


def write_json(path, value):
    """Write indented JSON through a sibling temporary file, replacing path.

    path:
        Destination file in an existing parent folder. The temporary file uses
        the destination suffix plus .tmp and is replaced into path after writing.

    value:
        JSON-serializable value. NaN and infinity are rejected.

    Returns:
        None. Writes two-space-indented JSON with a trailing newline.
        Serialization and filesystem errors propagate; a failed replacement
        can leave the temporary file behind.
    """
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_run_record(directory, artifact, *, status=None):
    """Write a run's readable metadata and enrich any accuracy-selected output.

    - Create directory if needed and replace config.json with available model,
      training, split, seed, and environment settings.
    - If <checkpoint stem>_accuracy_output.pt exists, load it on the CPU with
      weights_only=True. When marked highest_validation_accuracy, require its
      labels and history to match artifact, raising ValueError on a mismatch.
      Rewrite that file with artifact's metadata merged beneath its own fields,
      and artifact's training settings marked highest_validation_accuracy.
    - Replace history.json, using an empty list when history is absent, and
      regenerate README.md through write_run_readme.

    directory:
        Run folder receiving the metadata and containing any accuracy output.

    artifact:
        Run record supplying settings and history. Its checkpoint_path supplies
        the checkpoint stem, defaulting to directory/checkpoint.pt. Matching an
        accuracy output also requires labels. The supplied dictionary is not
        mutated, and the main output.pt and checkpoint weights are not written.

    status:
        Optional status passed to write_run_readme; None preserves an existing
        README status line.

    Returns:
        None. Updates files in place. Writes are not a single transaction:
        config.json may already be replaced if a later validation or write fails.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'config.json', {
        'model_config': artifact.get('model_config', {'model_name': 'lenet'}),
        'training_config': artifact.get('training_config', {}),
        'seed': artifact.get('seed'),
        'validation_fraction': artifact.get('validation_fraction'),
        'environment': artifact.get('environment', {}),
    })
    # Complete the accuracy-selected record with the same run/split settings.
    # Its own epoch, predictions and selection always take precedence.
    checkpoint = Path(artifact.get('checkpoint_path', directory / 'checkpoint.pt'))
    accuracy_output_path = directory / f"{checkpoint.stem}_accuracy_output.pt"
    if accuracy_output_path.is_file():
        accuracy_output = torch.load(accuracy_output_path, map_location='cpu', weights_only=True)
        if accuracy_output.get('checkpoint_selection') == 'highest_validation_accuracy':
            if not torch.equal(accuracy_output['labels'], artifact['labels']):
                raise ValueError('Accuracy output labels differ from the run validation labels')
            if accuracy_output['history'] != artifact.get('history', []):
                raise ValueError('Accuracy output history differs from the run history')
            accuracy_record = {**artifact, **accuracy_output}
            accuracy_record['training_config'] = {
                **artifact.get('training_config', {}),
                'checkpoint_selection': 'highest_validation_accuracy',
            }
            torch.save(accuracy_record, accuracy_output_path)
    history = artifact.get('history', [])
    write_json(directory / 'history.json', history)
    write_run_readme(directory, artifact, status=status)


def write_run_readme(directory, artifact=None, status=None):
    """Regenerate a run's README from saved metadata and the files present.

    - Preserve the existing status line unless status is supplied, and retain
      stripped text after the first exact "\n## Notes\n" marker.
    - Describe available validation metadata, list known artifact files and
      related Markdown notes, and count other files by extension.
    - Report unavailable training logs and missing or empty epoch history.

    directory:
        Existing run folder whose README.md is read, then replaced. Also reads
        history.json when present and inspects the folder's files.

    artifact:
        Optional run dictionary used without mutation. When None and output.pt
        exists, load the record with load_run; otherwise use the supplied
        dictionary or an empty one.

    status:
        Optional status string. Known values use friendly labels; other values
        have underscores replaced with spaces. None retains an existing status
        line, or omits it if none exists.

    Returns:
        None. Writes README.md with a trailing newline. Only the status line
        and Notes text are retained from an existing README; other prose is
        regenerated. Read, parse, load, and write errors propagate.
    """
    directory = Path(directory)
    readme_path = directory / 'README.md'
    current = readme_path.read_text() if readme_path.is_file() else ''
    human_notes = current.split('\n## Notes\n', 1)[1].strip() if '\n## Notes\n' in current else ''
    if artifact is None and (directory / 'output.pt').is_file():
        artifact = load_run(directory)
    artifact = artifact or {}
    labels = {'completed': 'Completed', 'allocated': 'Prepared; no result saved yet',
              'checkpoint_only_incomplete': 'Incomplete: checkpoint only',
              'missing_checkpoint': 'Incomplete: checkpoint missing',
              'interrupted_or_failed': 'Interrupted or failed'}
    known_status = next((line for line in current.splitlines() if line.startswith('**Status:** ')), None)
    lines = [f"# Run {directory.name}", '']
    if status is not None:
        lines += ['**Status:** ' + labels.get(status, status.replace('_', ' ')) + '.', '']
    elif known_status:
        lines += [known_status, '']

    if (directory / 'output.pt').is_file():
        count = len(artifact['labels']) if 'labels' in artifact else None
        text = '`output.pt` contains held-out validation logits (raw class scores), true labels and available run metadata.'
        if count is not None:
            text += f" {count:,} validation examples"
            if artifact.get('seed') is not None:
                text += f"; split seed {artifact['seed']}"
            if artifact.get('validation_fraction') is not None:
                text += f"; validation fraction {artifact['validation_fraction']:.0%}"
            text += '.'
        epoch = artifact.get('best_epoch')
        if epoch is not None:
            text += f" Saved checkpoint/output selection: minimum validation loss, epoch {epoch}."
        lines += [text, '']
    else:
        lines += ['No paired output has been saved for this record.', '']
    descriptions = {
        'checkpoint.pt': 'Minimum-validation-loss model weights.',
        'checkpoint_accuracy.pt': 'Highest-validation-accuracy model weights.',
        'checkpoint_accuracy_output.pt': 'Matching accuracy-selected scores, epoch, metrics and run settings.',
        'output.pt': 'Validation logits, labels and run metadata.',
        'config.json': 'Available model and training settings.',
        'history.json': 'Per-epoch metrics in JSON.',
        'run.log': 'Captured training progress.',
        'predictions.csv': 'Separately generated prediction rows.',
        'summary.json': 'Saved error-analysis summary.',
        'per_digit_metrics.csv': 'Per-digit validation metrics.',
        'confusion_matrix.png': 'Validation confusion matrix.',
        'all_digit_misses.png': 'Compact overview of validation mistakes.',
    }
    history_path = directory / 'history.json'
    no_history = history_path.is_file() and not json.loads(history_path.read_text())
    if no_history:
        descriptions['history.json'] = 'No per-epoch history was retained (empty array).'
    lines += ['| File | Contents |', '| --- | --- |']
    listed = set()
    for name, meaning in descriptions.items():
        if (directory / name).is_file():
            lines.append(f'| [{name}]({name}) | {meaning} |')
            listed.add(name)
    notes = sorted(p for p in directory.glob('*.md') if p.name not in {'README.md'})
    if notes:
        lines += ['', '**Related notes:** ' + ', '.join(f'[{p.name}]({p.name})' for p in notes) + '.']
        listed.update(p.name for p in notes)
    extra = [p for p in directory.iterdir() if p.is_file() and p.name not in listed | {'README.md'}]
    if extra:
        from collections import Counter
        counts = Counter(p.suffix or '(no extension)' for p in extra)
        lines += ['', 'Additional files in this folder: ' + ', '.join(f'{n} {suffix}' for suffix, n in sorted(counts.items())) + '.']
    missing = []
    if not (directory / 'run.log').is_file():
        missing.append('captured training log')
    if not history_path.is_file() or no_history:
        missing.append('per-epoch history')
    if missing:
        lines += ['', 'Unavailable in this record: ' + ', '.join(missing) + '.']
    if human_notes:
        lines += ['', '## Notes', '', human_notes]
    readme_path.write_text('\n'.join(lines) + '\n')
