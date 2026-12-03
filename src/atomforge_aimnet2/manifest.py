from atomforge_core.registry.model_manifest import ModelManifest

# The entry point in pyproject.toml targets this object. Components are referenced by
# "module:attr" strings, so registering the plugin imports nothing heavy.
torch_lj_manifest = ModelManifest(
    kind="torch-lj",
    model_spec="atomforge_aimnet2.spec:TorchLJ",
    executor_cls="atomforge_aimnet2.executor:TorchLJExecutor",
    supported_properties="atomforge_aimnet2.definitions:TorchLJSupportedProperties",
    environment_factory_cls="atomforge_aimnet2.environment:TorchLJEnvironmentFactory",
    metadata="atomforge_aimnet2.definitions:TorchLJMetadata",
    resource_capabilities="atomforge_aimnet2.definitions:TorchLJResourceCapabilities",
    # The distribution that provides this entry point. It is installed into the
    # worker environment alongside the requirements from the environment factory.
    distribution=["atomforge_aimnet2"],
    # Runs in the worker to report which accelerators are actually available.
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    # Optional: the declared facts about each variant.
    variant_info="atomforge_aimnet2.definitions:torch_lj_variant_info",
)
