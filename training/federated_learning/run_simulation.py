"""Avvia la simulazione federata su un solo PC: Flower crea --num-clients
client "virtuali" (processi separati gestiti da Ray) che si comportano
esattamente come client reali distribuiti in rete, solo senza la rete.

Prerequisiti:
    1. pip install -r requirements.txt
    2. python prepare_data.py ... (crea federated_data/)

Esempi:
    # FedAvg sulle GPU 0 e 1 (una GPU intera per client)
    python run_simulation.py --strategy fedavg --gpus 0,1

    # FedProx per confronto, stesso schedule
    python run_simulation.py --strategy fedprox --proximal-mu 0.01 --gpus 0,1

    # stesse varianti con dati condivisi (vedi --data-mode)
    python run_simulation.py --strategy fedavg --data-mode shared --gpus 0,1
    python run_simulation.py --strategy fedavg --data-mode shared-val --gpus 2,3

    # split non-IID per fonte delle immagini, 50/50 o 80/20
    python run_simulation.py --strategy fedavg --data-mode noniid --gpus 4,5
    python run_simulation.py --strategy fedavg --data-mode noniid --split-ratio 80/20 --gpus 4,5

    # prova veloce della pipeline: 2 round da 1 epoca su 10% dei dati
    python run_simulation.py --run-name smoke --rounds 2 --local-epochs 1 --fraction 0.1 --gpus 0,1

Modalita' dei dati (--data-mode), tutte a partire da federated_data/:
    split      ogni client: il proprio train e il proprio val (default, silos)
    shared     ogni client: tutto il train e tutto il val
    shared-val ogni client: il proprio train, val unico (unione dei val)
    noniid     train diviso per fonte delle immagini (ppe_*, Video*, COCO, ...),
               ogni fonte a un solo client, proporzioni da --split-ratio
               (default parti uguali); val unico come in shared-val

Ogni run scrive in runs/<run-name>/ (default: strategia, piu' la modalita'
dei dati se non e' split, es. fedavg_shared, fedprox_sharedval, fedavg_noniid_80-20):
    global_model/global_round_<N>.pt   modello globale dopo ogni round
    global_model/best_global.pt        modello globale migliore sul val federato
    history.json                       metriche di val per round
    run_config.json                    configurazione usata
    data/client_<id>.yaml              YAML dei client (solo shared/shared-val/noniid)
    data/split.json                    fonti e classi per client (solo noniid)
    client/client_<id>/round_<N>/      log del training locale di Ultralytics

Tutti gli argomenti vengono passati a client e server come variabili
d'ambiente FL_* (vedi fl_config.load_settings): i processi Ray le ereditano
dal processo che lancia la simulazione.
"""
import argparse
import os
import sys
from pathlib import Path

FL_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=("fedavg", "fedprox", "fedavgm"), default="fedavg")
    parser.add_argument("--run-name", default=None, help="sottocartella di runs/ (default: strategia[_modalita' dati])")
    parser.add_argument(
        "--client-checkpoint", choices=("last", "best"), default="last",
        help="pesi che ogni client rimanda al server: ultima epoca (default) o migliore sul val locale",
    )
    parser.add_argument("--base-model", default="base_models/yolov8m-worldv2.pt", help="checkpoint di partenza")
    parser.add_argument("--model-type", choices=("auto", "world", "standard"), default="auto")
    parser.add_argument("--data-dir", default="federated_data")
    parser.add_argument(
        "--data-mode", choices=("split", "shared", "shared-val", "noniid"), default="split",
        help="split: train e val per client; shared: train e val comuni; shared-val: train per client, val comune; "
        "noniid: train diviso per fonte delle immagini, val comune",
    )
    parser.add_argument(
        "--split-ratio", default=None,
        help="solo noniid: quota di train per client, es. 50/50 (default) o 80/20 (client_0/client_1)",
    )
    parser.add_argument("--num-clients", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--optimizer", default="MuSGD", help="come il training centralizzato (optimizer=auto -> MuSGD)")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="warmup, solo nel primo round")
    parser.add_argument("--close-mosaic", type=int, default=10, help="ultime N epoche globali senza mosaic")
    parser.add_argument("--proximal-mu", type=float, default=0.01, help="solo fedprox")
    parser.add_argument("--server-lr", type=float, default=1.0, help="solo fedavgm")
    parser.add_argument("--server-momentum", type=float, default=0.9, help="solo fedavgm")
    parser.add_argument("--fraction", type=float, default=1.0, help="frazione dei dati di train usata (per test veloci)")
    parser.add_argument("--gpus", default=None, help="GPU da usare, es. 0,1 (imposta CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--cpus-per-client", type=int, default=8)
    parser.add_argument("--allow-cpu", action="store_true", help="consenti il training su CPU se non ci sono GPU")
    parser.add_argument("--overwrite", action="store_true", help="consenti di riusare una cartella di run esistente")
    return parser.parse_args()


def export_settings(args: argparse.Namespace) -> None:
    env = {
        "FL_STRATEGY": args.strategy,
        # vuoto = default calcolato da fl_config.default_run_name
        "FL_RUN_NAME": args.run_name or "",
        "FL_CLIENT_CHECKPOINT": args.client_checkpoint,
        "FL_BASE_MODEL": args.base_model,
        "FL_MODEL_TYPE": args.model_type,
        "FL_DATA_DIR": args.data_dir,
        "FL_DATA_MODE": args.data_mode,
        "FL_SPLIT_RATIO": args.split_ratio or "",
        "FL_NUM_CLIENTS": args.num_clients,
        "FL_ROUNDS": args.rounds,
        "FL_LOCAL_EPOCHS": args.local_epochs,
        "FL_BATCH_SIZE": args.batch,
        "FL_IMGSZ": args.imgsz,
        "FL_OPTIMIZER": args.optimizer,
        "FL_LR0": args.lr0,
        "FL_LRF": args.lrf,
        "FL_MOMENTUM": args.momentum,
        "FL_WARMUP_EPOCHS": args.warmup_epochs,
        "FL_CLOSE_MOSAIC": args.close_mosaic,
        "FL_PROXIMAL_MU": args.proximal_mu,
        "FL_SERVER_LR": args.server_lr,
        "FL_SERVER_MOMENTUM": args.server_momentum,
        "FL_FRACTION": args.fraction,
        "FL_ALLOW_CPU": "1" if args.allow_cpu else "0",
    }
    os.environ.update({key: str(value) for key, value in env.items()})
    if args.gpus is not None:
        # va impostata prima di qualsiasi inizializzazione CUDA e di ray.init
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus


def main() -> None:
    args = parse_args()
    if args.split_ratio and args.data_mode != "noniid":
        sys.exit("--split-ratio si usa solo con --data-mode noniid")
    os.chdir(FL_ROOT)  # percorsi relativi e file scaricati da Ultralytics restano qui
    export_settings(args)

    import torch
    from flwr.simulation import run_simulation

    from client_app import app as client_app
    from fl_config import load_settings
    from fl_data import write_client_yamls
    from server_app import app as server_app

    settings = load_settings()
    existing = list(settings.global_model_dir.glob("global_round_*.pt"))
    if existing and not args.overwrite:
        sys.exit(
            f"{settings.run_dir} contiene gia' {len(existing)} modelli globali: usa un altro --run-name "
            "oppure --overwrite."
        )
    split_report = write_client_yamls(settings)
    if split_report is not None:
        for partition_id, info in split_report["clients"].items():
            classes = ", ".join(f"{name} {share:.0%}" for name, share in info["class_share"].items())
            print(
                f"[FL] client_{partition_id}: {info['images']} immagini ({info['share']:.0%}) | "
                f"fonti: {', '.join(info['sources'])} | oggetti: {classes}"
            )

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0 and not args.allow_cpu:
        sys.exit(
            f"Nessuna GPU visibile (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
            f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}). Usa --allow-cpu per la CPU."
        )
    if 0 < num_gpus < settings.num_clients:
        print(f"[FL] {num_gpus} GPU per {settings.num_clients} client: i client allenano a turno, non in parallelo.")
    for index in range(num_gpus):
        print(f"[FL] GPU {index}: {torch.cuda.get_device_name(index)}")
    print(
        f"[FL] Run: {settings.run_dir} | strategia={settings.strategy} | dati={settings.data_mode} "
        f"| pesi client={settings.client_checkpoint}"
    )

    # Una GPU intera per client: con una frazione Ray mette piu' client sulla
    # stessa scheda senza isolarne la memoria (out-of-memory, spesso visibile
    # come "CUDNN_STATUS_NOT_INITIALIZED").
    backend_config = {
        "client_resources": {"num_cpus": args.cpus_per_client, "num_gpus": 1.0 if num_gpus else 0.0},
        "init_args": {"num_gpus": num_gpus},
    }

    # run_simulation() restituisce sempre None: l'andamento round per round e'
    # nei log e in runs/<run-name>/history.json.
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=settings.num_clients,
        backend_config=backend_config,
    )
    print("\nSimulazione terminata.")
    print(f"Modello globale migliore: {settings.global_model_dir / 'best_global.pt'}")
    print(f"Valutazione sul test set: python evaluate_global.py --run {settings.run_name} --compare-backend")


if __name__ == "__main__":
    main()
