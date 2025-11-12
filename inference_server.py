import os
import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
from abc import ABC, abstractmethod
import traceback
import time
import gc
import csv
from utils import flatten_dict
from datetime import datetime
from pathlib import Path

class OOMException(Exception):
  """Raised when inference exceeds available memory."""
  pass

class ThreadLogger:
  name: str
  error_queue: mp.Queue
  
  def __init__(self, name: str, error_queue: mp.Queue, verbose: bool = False):
    self.name = name
    self.error_queue = error_queue
    self.verbose = verbose
    
  def info(self, msg: str):
    print(f"[INFO {self.name}] {msg}")
  
  def debug(self, msg: str):
    if self.verbose:
      print(f"[DEBUG {self.name}] {msg}")
  
  def error(self, err: str, tb: str | None = None):
    # print(f"[ERR {self.name}] {err}")
    self.error_queue.put((err, tb))

class InferenceServer(ABC):
  n_gpus: int
  models: list[nn.Module]
  working_dir: str

  def __init__(self, n_gpus: int, working_dir: str = "./inference_server_working"):
    # torch.set_num_threads(1)
    if mp.get_start_method(allow_none=True) != 'spawn':
      mp.set_start_method('spawn', force=True)
    self.n_gpus = n_gpus
    self.models = []
    self.working_dir = working_dir
    print(f"{self.__class__.__name__} initialized with {n_gpus} GPUs")
    

  def destroy(self):
    if not self.models:
      return
    for model in self.models:
      del model
    del self.models
    gc.collect()
    time.sleep(15)

  @abstractmethod
  def load_models(self) -> list[nn.Module]:
    raise NotImplementedError("Replace with real model loading call")

  @abstractmethod  
  def split_input(self, input_embeds: torch.Tensor) -> list[torch.Tensor]:
    raise NotImplementedError("Replace with real splitting call")
  
  # This method is now re-entrant, so no harm in calling it multiple times (use force to load models again)
  def prepare(self, force: bool = False):
    if force or not self.models:
      self.models = self.load_models()

  @staticmethod
  @abstractmethod
  def _infer(logger: ThreadLogger, rank: int, world: int, model: nn.Module, split_input: torch.Tensor, output: torch.Tensor) -> None:
    """Thread worker"""
    raise NotImplementedError("Replace with per-thread inference call")

  @classmethod
  def _infer_wrapper(cls, error_queue, rank, world, *args, **kwargs):
    """
    Wrapper that calls the subclass's _infer method and captures exceptions.
    """

    logger = ThreadLogger(f"{cls.__name__} Rank {rank}", error_queue, verbose=True)
    logger.debug("in _infer_wrapper")
    try:
      os.environ['MASTER_ADDR'] = 'localhost'
      os.environ['MASTER_PORT'] = str(12345)
      os.environ['WORLD_SIZE'] = str(world)
      os.environ['RANK'] = str(rank)
      start = time.perf_counter()
      cls._infer(logger, rank, world, *args, **kwargs)
      _infer_time = time.perf_counter() - start
      if hasattr(args[0], "get_benchmark"):
        error_queue.put((None, {"_infer_time": _infer_time, **args[0].get_benchmark()}))
      logger.info(f"finished _infer in {_infer_time*1000:.0f} ms")
      logger.debug("destroying process group")
      if dist.is_initialized():
        dist.destroy_process_group()
      logger.debug("destroyed process group")
    except Exception as err:
      tb = traceback.format_exc()
      logger.error(str(err), tb)
      # Adding this here even though it causes problems because we have a band-aid solution for deadlocks (identifying and terminating the process) below
      if dist.is_initialized():
        dist.destroy_process_group()

  def infer(self, input_embeds: torch.Tensor) -> torch.Tensor:
    request_time = datetime.now().isoformat()
    output = torch.empty_like(input_embeds, dtype=torch.float32, device='cpu')
    split_input_embeds = self.split_input(input_embeds)
    processes = []
    error_queues = []

    for i in range(self.n_gpus):
      error_queue = mp.Queue()
      error_queues.append(error_queue)
      p = mp.Process(target=self._infer_wrapper, args=(error_queue, i, len(self.models), self.models[i], split_input_embeds[i], output))
      p.start()
      processes.append(p)
      
    for p in processes:
      # TODO: scale timeout to number of gpus + input size for now? (when process group doesn't get automatically destroyed)
      # Square of 
      p.join(timeout=15 * (self.n_gpus ** 2))

    # Because sometimes there is a deadlock between the spawned processes, timeout is necessary
    # If timed out, we terminate the process
    # The exact reason for the deadlock is unknown
    # Hypothesis: cuda0 process takes a bit more memory than others. So, for very low sequence lengths, processes other than cuda1 wait for cuda0 to reach an all-reduce barrier but cuda0 errors out.
    for i, p in enumerate(processes):
      if p.is_alive():
        print(f"Process {i} timeout. Terminating....")
        del split_input_embeds[i]
        del error_queues[i]
        gc.collect()
        p.terminate()
        print(f"terminated")
        # better (but only available in python 3.14)
        # p.interrupt()

    benchmarks = []
    for i, eq in enumerate(error_queues):
      err = None if eq.empty() else eq.get_nowait()
      if err is not None and err[0] is not None:
        msg, tb = err
        # if dist.is_initialized():
        #   dist.destroy_process_group()
        # torch.cuda.empty_cache()
        if "CUDA out of memory" in str(msg):
          raise OOMException()
        raise Exception(f"Child process {i} failed:\n{msg}\nTraceback:\n{tb}")
      else:
        if err is None: continue
        additional_info = {
          "timestamp": request_time,
          "n_gpus": self.n_gpus,
          "batch_size": input_embeds.shape[0],
          "seq_len": input_embeds.shape[1],
          "embedding_size": input_embeds.shape[2],
          "dtype": input_embeds.dtype,
          "rank": i,
        }
        benchmarks.append({**additional_info, **flatten_dict(err[1])})
      
    if benchmarks:
      benchmark_file = os.path.join(self.working_dir, f"benchmark_{self.__class__.__name__}.csv")
      csv_cols = benchmarks[0].keys()
      if not os.path.exists(benchmark_file):
        os.makedirs(Path(benchmark_file).parent, exist_ok=True)
        with open(benchmark_file, "w", newline="") as fp:
          writer = csv.DictWriter(fp, fieldnames=csv_cols)
          writer.writeheader()
      with open(benchmark_file, "a", newline="") as fp:
          writer = csv.DictWriter(fp, fieldnames=csv_cols)
          writer.writerows(benchmarks)

    del error_queues
    del split_input_embeds

    return output