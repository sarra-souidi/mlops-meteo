"""
deploiement_prefect.py
Planifie le lancement automatique des flows (une fois par jour).

Lancement : python deploiement_prefect.py
(avec le serveur Prefect démarré dans un autre terminal)
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_train, flow_evaluate, flow_code

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02:00 (heure de Tunis)
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
            tags=["mlops", "full-pipeline"],
        ),
        # Entraînement : tous les jours à 03:00
        flow_train.to_deployment(
            name="ml-pipeline-train",
            schedules=[CronSchedule(cron="0 3 * * *", timezone="Africa/Tunis")],
            tags=["mlops", "train"],
        ),
        # Évaluation et code : lancés manuellement
        flow_evaluate.to_deployment(name="ml-pipeline-evaluate", tags=["mlops"]),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["mlops", "code"]),
    )
