# English paths and legacy assets

Source folders, filenames, maintained imports and documentation paths use English. Internal Python symbols, model labels, checkpoint keys and JSON/CSV schemas are retained for compatibility.

`configs/path_migration.json` records old-to-new paths. `repository_paths.py` resolves legacy path components when project code joins paths. Existing private manifest contents and historical hashes are not rewritten.

The optional private-asset importer reads the original private directory names and copies assets into the English layout. It does not modify the source project. Run it first without `--apply` to preview the operation. Biometric assets and weights remain excluded from Git.

The repository root is located relative to source files, so the enclosing folder can be renamed. No new training or full benchmark execution was performed during this migration; checks cover imports, synthetic model operations and path compatibility.
