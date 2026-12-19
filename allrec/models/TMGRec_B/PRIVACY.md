# Privacy and release scope

This directory distributes source code, model configuration, and documentation.
It does not distribute interaction histories, datasets, checkpoints, memory
vectors, candidate-record JSON files, logs, credentials, or private contacts.

Experiment tracking is disabled by default with `use_swanlab: False`. If you opt
in, review the host framework's tracker settings and provider policy first.
Configure credentials outside source control. Downloading features, pretrained
models, or datasets follows the behavior and terms of their respective providers.

Run-generated caches can contain item histories, target IDs, absolute paths, and
weight-derived representations. Treat them as private artifacts. Keep them
outside published source archives; the local ignore rules cover common outputs,
but ignore rules do not remove files already tracked by Git or sanitize history.
Review the complete repository, its history, external configuration, and any
archive contents separately before publication.

Leave sample-level diagnostics disabled when logs may be shared. Redact paths,
user/item identifiers, and credentials from support reports. This source cleanup
does not alter or anonymize the underlying datasets and runtime outputs.

Report suspected disclosure privately through the hosting project's private
security-reporting channel when one is available. Do not post secrets or personal
information in public issues. No personal contact address is embedded here.
