from atomforge_core.registry.model_manifest import ModelManifest

aimnet2_manifest = ModelManifest(
    kind="aimnet2",
    model_spec="atomforge_aimnet2.spec:AIMNet2",
    executor_cls="atomforge_aimnet2.executor:AIMNet2Executor",
    supported_properties="atomforge_aimnet2.definitions:AIMNet2SupportedProperties",
    environment_factory_cls="atomforge_aimnet2.environment:AIMNet2EnvironmentFactory",
    metadata="atomforge_aimnet2.definitions:AIMNet2Metadata",
    resource_capabilities="atomforge_aimnet2.definitions:AIMNet2ResourceCapabilities",
    distribution=["atomforge_aimnet2"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_aimnet2.definitions:aimnet2_variant_info",
)
