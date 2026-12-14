# Security

Report security issues privately through GitHub's private vulnerability reporting
feature when enabled. Otherwise open a minimal issue requesting private contact
without publishing sensitive details. Only the latest release is maintained.

Model loading uses local safetensors. Use trusted files and tokenizer configs.
Keep untrusted grammars in processes with time and memory quotas. Internal caps
bound individual structures and cannot guarantee an OS-wide memory ceiling.
The benchmark writes prompts and outputs to local reports. Use synthetic data.
No generated action is executed. Check completion, validate independently,
then apply application-level authorization and semantic checks before using data.
