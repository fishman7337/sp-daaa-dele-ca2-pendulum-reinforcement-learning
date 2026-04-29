from pathlib import Path

from pendulum_dqn.config import (
    AgentConfig,
    EnvironmentConfig,
    ProjectConfig,
    TrainingConfig,
    load_config,
    save_config,
)


def test_project_config_ignores_unknown_yaml_fields():
    config = ProjectConfig.from_mapping(
        {
            "environment": {"name": "Pendulum-v1", "unknown": "ignored"},
            "agent": {"variant": "double_dqn", "hidden_size": 128},
            "training": {"episodes": 5},
        }
    )

    assert isinstance(config.environment, EnvironmentConfig)
    assert isinstance(config.agent, AgentConfig)
    assert isinstance(config.training, TrainingConfig)
    assert config.agent.variant == "double_dqn"
    assert config.agent.hidden_size == 128
    assert config.training.episodes == 5


def test_project_config_round_trip_dict_shape():
    config = ProjectConfig()
    data = config.to_dict()

    assert set(data) == {"environment", "agent", "training"}
    assert data["environment"]["name"] == "Pendulum-v1"


def test_save_and_load_config(tmp_path: Path):
    path = tmp_path / "nested" / "config.yaml"
    expected = ProjectConfig(
        environment=EnvironmentConfig(seed=7),
        agent=AgentConfig(variant="rainbow"),
        training=TrainingConfig(episodes=3),
    )

    save_config(expected, path)
    loaded = load_config(path)

    assert loaded == expected
