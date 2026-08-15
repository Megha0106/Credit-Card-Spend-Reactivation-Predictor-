"""
Production training entry-point.

Wires the OOP components together: DataIngestion -> ModelTrainer -> save.
This is the *production* counterpart to the exploratory notebook in notebooks/.

Run:  python -m reactivation_ml.model.train
"""

from __future__ import annotations

from reactivation_ml.core.data_ingestion import DataIngestion
from reactivation_ml.core.logger import get_logger
from reactivation_ml.core.model_trainer import ModelTrainer

logger = get_logger("model.train")


def main() -> None:
    ingestion = DataIngestion()
    raw = ingestion.load()
    dormant = ingestion.build_dormant_with_target(raw)

    trainer = ModelTrainer()
    metrics = trainer.train(dormant)
    trainer.save()

    logger.info("Training complete. Metrics: %s", metrics)
    print("Model quality metrics:", metrics)


if __name__ == "__main__":
    main()
