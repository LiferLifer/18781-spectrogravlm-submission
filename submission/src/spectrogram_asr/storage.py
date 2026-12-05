from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Workspace:
    project: Path
    data: Path
    cache: Path
    runs: Path
    weights: Path = None
    feature_cache: Path = None

    def create(self):
        self.weights = self.weights or self.cache / "models"
        self.feature_cache = self.feature_cache or self.data / "features"
        for name in self.__dataclass_fields__:
            path = Path(getattr(self, name)).resolve()
            setattr(self, name, path)
            path.mkdir(parents=True, exist_ok=True)
        return self

    @classmethod
    def from_dict(cls, value):
        return cls(**{name: Path(path) for name, path in value.items()}).create()
