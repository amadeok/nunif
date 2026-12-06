import configparser
import copy
import gc
import json
import os
import tempfile
import random
import subprocess
import time
import threading
import uuid
import av
import queue
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Literal, Tuple
import cv2
import numpy as np
import torch

from .realtime_player_seek_gui import SeekBarApp
print("torch", torch.__version__)
from concurrent.futures import  Future
from performanceTimer import Counter
import pygetwindow as gw, math, pywintypes

from torchvision.transforms import (
    functional as TF,
    InterpolationMode)

import re
from pynput import mouse
import win32gui,win32pipe, win32file
import keyboard

import time, shutil

from .realtime_player_utils import *
from global_hotkeys import register_hotkeys, start_checking_hotkeys


def mpv_binary_exists(binary):
    if not binary:
        return False
    if os.path.isabs(binary):
        return os.path.isfile(binary)
    return shutil.which(binary) is not None


def resolve_mpv_binary(binary, *search_dirs):
    """Resolve a bare binary name against PATH and the given directories."""
    if not binary or os.path.isabs(binary):
        return binary
    if shutil.which(binary):
        return binary
    for directory in search_dirs:
        if directory:
            candidate = os.path.join(directory, binary)
            if os.path.isfile(candidate):
                return candidate
    return binary


def find_animejanai_root(path=None):
    """Locate an mpv-AnimeJaNai install (the mpv fork with the aji filter)."""
    candidates = []
    if path:
        candidates.append(path)
    if os.environ.get("ANIMEJANAI_HOME"):
        candidates.append(os.environ["ANIMEJANAI_HOME"])
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(os.path.join(os.environ["LOCALAPPDATA"], "Programs", "mpv-AnimeJaNai"))

    for candidate in candidates:
        candidate = os.path.abspath(os.path.expandvars(os.path.expanduser(candidate)))
        if os.path.isfile(candidate):
            candidate = os.path.dirname(candidate)
        if (os.path.isfile(os.path.join(candidate, "animejanai", "inference", "aji.dll")) and
                os.path.isfile(os.path.join(candidate, "mpv.com"))):
            return candidate
    return None


def animejanai_rife_model(rife_dir):
    """Return the newest base RIFE model number, e.g. rife_v4.26.onnx -> 426."""
    pattern = re.compile(r"^rife_v(\d+)\.(\d+)\.onnx$")
    versions = []
    try:
        for name in os.listdir(rife_dir):
            match = pattern.match(name)
            if match:
                versions.append((int(match.group(1)), int(match.group(2))))
    except OSError:
        pass
    if not versions:
        return 426
    major, minor = max(versions)
    return major * 100 + minor


def animejanai_slot_names(root):
    """Return {slot_number: profile_name} from the user's animejanai.conf."""
    user_conf = os.path.join(root, "animejanai", "animejanai.conf")
    config = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    slots = {}
    try:
        if config.read(user_conf, encoding="utf-8"):
            for section in config.sections():
                match = re.match(r"^slot_(\d+)$", section)
                if match:
                    slots[int(match.group(1))] = config.get(section, "profile_name", fallback="")
    except (configparser.Error, OSError) as e:
        print(f"Could not read {user_conf}: {e}")
    return slots


def create_animejanai_conf(root, multiplier, slot=None):
    """Generate an AnimeJaNai chain for the pipeline.

    slot=None -> a RIFE-only chain (no upscaling).
    slot=N    -> copy chain 1 of the user's slot N (upscaling model) and
                 override its resolution/fps range and RIFE factor.

    Returns (conf_path, rife_model, profile_name).
    """
    animejanai_dir = os.path.join(root, "animejanai")
    global_opts = {
        "config_version": "3",
        "backend": "TensorRT",
        "backend_auto_fallback": "no",
        "logging": "yes",
        "reuse_held_frames": "yes",
        "native": "on",
    }
    user_conf = os.path.join(animejanai_dir, "animejanai.conf")
    config = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    try:
        if config.read(user_conf, encoding="utf-8") and config.has_section("global"):
            for key, value in config.items("global"):
                global_opts[key] = value
    except (configparser.Error, OSError) as e:
        print(f"Could not read {user_conf}: {e}")
    global_opts["default_slot"] = "1"

    rife = int(multiplier) > 1
    model = animejanai_rife_model(os.path.join(animejanai_dir, "rife"))
    profile_name = None
    chain = {}

    section = f"slot_{int(slot)}" if slot else None
    if section and config.has_section(section):
        profile_name = config.get(section, "profile_name", fallback=section)
        # Take the first chain in the profile (chain_1) and renumber it to 1.
        chain_prefix = None
        for key in config.options(section):
            match = re.match(r"^(chain_\d+_)", key)
            if match:
                chain_prefix = match.group(1)
                break
        if chain_prefix:
            for key in config.options(section):
                if key.startswith(chain_prefix):
                    chain["chain_1_" + key[len(chain_prefix):]] = config.get(section, key)
        else:
            print(f"AnimeJaNai slot {slot} has no model chain, using RIFE only")
            profile_name = None
    elif section:
        print(f"AnimeJaNai slot {slot} not found in {user_conf}, using RIFE only")

    if chain:
        # Make the chain always match and force the requested RIFE factor.
        chain["chain_1_min_resolution"] = "0x0"
        chain["chain_1_max_resolution"] = "16384x16384"
        chain["chain_1_min_fps"] = "0"
        chain["chain_1_max_fps"] = "1000"
    else:
        chain = {
            "chain_1_min_resolution": "0x0",
            "chain_1_max_resolution": "16384x16384",
            "chain_1_min_fps": "0",
            "chain_1_max_fps": "1000",
        }
        profile_name = None
    chain["chain_1_rife"] = "yes" if rife else "no"
    if rife:
        chain.setdefault("chain_1_rife_model", str(model))
        chain["chain_1_rife_factor_numerator"] = str(int(multiplier))
        chain["chain_1_rife_factor_denominator"] = "1"
    else:
        chain.pop("chain_1_rife_model", None)
    chain.setdefault("chain_1_rife_scene_detect_threshold", "0.150")
    chain.setdefault("chain_1_rife_ensemble", "no")
    chain.setdefault("chain_1_rife_before_upscale", "yes")

    lines = ["[global]"]
    lines.extend(f"{key}={value}" for key, value in global_opts.items())
    lines.extend([
        "",
        "[slot_1]",
        f"profile_name={profile_name or 'nunif-rife'}",
    ])
    lines.extend(f"{key}={value}" for key, value in chain.items())
    lines.append("")

    out_dir = os.path.join(tempfile.gettempdir(), "nunif_animejanai")
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"slot{int(slot)}" if profile_name else "rife"
    conf_path = os.path.join(out_dir, f"{suffix}_x{max(1, int(multiplier))}_{os.getpid()}.conf")
    with open(conf_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return conf_path, model, profile_name


class StoppableQueue:
    STOPPED = 0
    def __init__(self, maxsize=None):
        self.q = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.put_count= ThreadSafeValue[int](0)
    def get_put_count(self):return self.put_count.get()
    
    def reset_event(self): self.stop_event.clear()

    def put(self, item, block=True, timeout=None):
        """Put an item into the queue, respecting the stop event."""
        while not self.stop_event.is_set():
            try:
                # if type(item) ==  bool and item == False:
                #     print("false")
                self.q.put(item, block=block, timeout=1 if timeout is None else timeout)
                self.put_count.increment()
                return True
            except queue.Full:
                if not block or (timeout is not None and timeout <= 0):
                    return False#raise
                continue
        return False
        raise queue.Full("Queue stopped")
    
    def qsize(self): return self.q.qsize()

    def get(self, *args, **kwargs): return self.q.get(*args, **kwargs)
    
    def stoppable_get(self):
        while not self.stop_event.is_set():
            try:
                return self.q.get(timeout=1)
            except queue.Empty:
                continue
        return False
        raise queue.Empty("Queue stopped")

    def stop(self):
        self.stop_event.set()
        
class HLSEncoder:
    def __init__(self, input_f, output_dir, args, ff_hls_time=6, ff_hls_list_size=0):
        self.input_file = input_f
        self.ff_hls_time = ff_hls_time
        self.ff_hls_list_size = ff_hls_list_size
        self.seg_delta_pause_thres = 2
        self.subtitle_id = 1
        self.restart_mpv_decode_on_seek = True
        self.animejanai_root = find_animejanai_root(getattr(args, "animejanai_path", None))
        self.rife_backend = getattr(args, "rife_backend", "auto")
        if self.rife_backend == "auto":
            self.rife_backend = "animejanai" if self.animejanai_root else "vapoursynth"

        # AnimeJaNai upscaling only makes sense for the local player: the HLS
        # stream is sized for the headset/client and must stay at out_width.
        self.animejanai_upscale = bool(getattr(args, "animejanai_upscale", 1)) and args.output_mode == "local_mpv"
        self.animejanai_slot = int(getattr(args, "animejanai_slot", 1) or 0)
        if self.animejanai_slot <= 0:
            self.animejanai_upscale = False

        # Pin mpv's AnimeJaNai CUDA/TensorRT work to one GPU so it does not
        # contend with nunif's depth/stereo models. `None` means "no pinning".
        self.animejanai_gpu = None
        requested_gpu = getattr(args, "animejanai_gpu", None)
        if requested_gpu is not None:
            # Explicit value: negative means "do not pin" (see --animejanai-gpu).
            self.animejanai_gpu = int(requested_gpu)
            if self.animejanai_gpu < 0:
                self.animejanai_gpu = None
        elif self.rife_backend == "animejanai":
            # Default: keep one GPU free for mpv by moving it to the first GPU
            # that nunif's --gpu list does not use.
            try:
                device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            except Exception:
                device_count = 0
            nunif_gpus = {int(g) for g in (getattr(args, "gpu", None) or [0]) if int(g) >= 0}
            free_gpus = [g for g in range(device_count) if g not in nunif_gpus]
            if free_gpus:
                self.animejanai_gpu = free_gpus[0]
        if self.animejanai_gpu is not None:
            try:
                visible_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            except Exception:
                visible_count = 0
            if visible_count and self.animejanai_gpu >= visible_count:
                print(f"animejanai gpu {self.animejanai_gpu} does not exist, not pinning")
                self.animejanai_gpu = None

        self.mpv_bin = resolve_mpv_binary(
            getattr(args, "mpv_bin", None), self.animejanai_root)
        if not self.mpv_bin:
            # The direct mpv.exe supports stdin/stdout pipes and IPC, and unlike
            # mpv.com it is the real process (killing it cannot orphan a child).
            animejanai_mpv = os.path.join(self.animejanai_root, "mpv.exe") if self.animejanai_root else None
            if self.rife_backend == "animejanai" and animejanai_mpv and os.path.isfile(animejanai_mpv):
                self.mpv_bin = animejanai_mpv
            else:
                self.mpv_bin = "mpv_.com"
        # self.mpv_bin = os.path.join(os.path.expanduser("~"), r"rifef _\mpv-x86_64-v3-20250824-git-5faec4e\mpv.com") 
        self.use_ffmpeg_encoder = True
        self.output_pixel_format = getattr(args, "output_pix_fmt", "yuv420p")
        self.args = args
        ###
        self.use_single_ffmpeg_decoder = True
        self.safe_audio_mode = False
        self.b_print_debug = 0
        # default_level = "info" if self.args.output_mode == "hls_ffmpeg" else "status"
        default_level = "warning" if self.args.output_mode == "hls_ffmpeg" else "info"
        self.mpv_log_levels = {"video_decode": "error", "audio_decode": "error", "interpolate": "info", "encode": default_level }
        #mpv log level: fatal error warn info status v debug trace
        #ffmpeg log levels:  quiet panic fatal error warning info verbose debug trace 
        if not mpv_binary_exists(self.mpv_bin):
            animejanai_mpv = os.path.join(self.animejanai_root, "mpv.exe") if self.animejanai_root else None
            if animejanai_mpv and os.path.isfile(animejanai_mpv):
                print(f"mpv binary {self.mpv_bin!r} not found, using {animejanai_mpv}")
                self.mpv_bin = animejanai_mpv
        assert mpv_binary_exists(self.mpv_bin), f"mpv binary not found: {self.mpv_bin}"

        # ytdlp_options = 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best'
        # self.ytdlp_video_options = 'bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/bestvideo' 
        # self.ytdlp_audio_options = 'bestaudio[ext=m4a]/bestaudio'
        self.using_ytdlp = is_url(self.input_file)

        pipe_id = str(uuid.uuid4())[:8]

        self.decode_audio_mpv_ipc_pipe_name = None# f'\\\\.\\pipe\\iw3_decode_audio_mpv_ipc_pipe___{pipe_id}'
        self.decode_video_mpv_ipc_pipe_name = None# f'\\\\.\\pipe\\iw3_decode_video_mpv_ipc_pipe___{pipe_id}'
        self.encode_mpv_ipc_pipe_name = f'\\\\.\\pipe\\iw3_encode_mpv_ipc_pipe___{pipe_id}'
        self.interpolate_ipc_control_pipe = f"\\\\.\\pipe\\iw3_rife_output_ipc_pipe___{pipe_id}"

        self.interpolate_output_pipe_name = f"\\\\.\\pipe\\iw3_rife_output_{pipe_id}"
        self.encode_mpv_pipe_name = f'\\\\.\\pipe\\iw3_encode_mpv_pipe__{pipe_id}'
        
        self.new_frames_flag = None
        self.keyframes = []
        self.decode_audio_mpv_proc = None
        self.decode_video_mpv_proc = None
        self.interpolate_process = None
        
        # self.dont_use_ytdlp_url = False
        if not self.using_ytdlp:
            cap = cv2.VideoCapture(self.input_file)
            video_info = int(cap.get(3)), int(cap.get(4)), cap.get(5)
            self.width, self.height, self.fps = video_info
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_duration = frame_count / self.fps
            cap.release()
        else:
            self.yt_dlp_info = get_yt_dlp_otions(self.input_file, 1080)
            video_fmt = self.yt_dlp_info["best_video_fmt"]
            audio_fmt = self.yt_dlp_info["best_audio_fmt"]
            # info  = self.yt_dlp_info["info"]
            info = video_fmt.get("width", None),video_fmt.get("height", None),video_fmt.get("fps", None), self.yt_dlp_info["info"].get("duration",None)
            
            if not all(info):
                print("yt-dlp format doesn't contain all info, trying ffprobe")
                info = get_video_info(video_fmt["url"])
            if not all(info):
                # info = get_video_info(self.input_file)
                # self.dont_use_ytdlp_url = True
                print("ffprobe failed to get info") 
                assert False
            self.width, self.height, self.fps,self.video_duration = info
        
        self.ori_fps = self.fps
        if self.args.max_input_fps :
            if  self.args.max_input_fps >= self.fps:
                print("self.args.max_input_fps > self.fps, ignoring")
            else:
                self.fps = self.args.max_input_fps
                print("Setting max input fps: ", self.fps)

            
            # self.video_duration = self.yt_dlp_info["info"]["duration"]

            # info = download_url_to_temp(self.input_file, f'{audio_fmt["format_id"]}', True, True )
        self.sync_queue = queue.Queue()
        
        #####interpolation
        self.interpolate_conf_map = {
            "trtDll_path": "RIFE_PLAYER_TRT_DLL_PATH", 
            # "rootBin": "RIFE_PLAYER_ROOT_PATH",
            "mlrtScriptPath": "RIFE_PLAYER_MLRT_SCRIPT_PATH"
        }
        self.interpolation_multiplier = args.int_mult 
        if args.auto_settings:
            if self.fps > 30:
                print("Fps > than 30, overriding interpolation multipler and model")
                self.interpolation_multiplier = 1
                self.args.depth_model = "Any_V2_S"

        self.animejanai_conf = None
        self.vsScriptPath = None
        self.rife_mpv_bin = self.mpv_bin
        self.player_mpv_bin = resolve_mpv_binary(
            getattr(args, "player_mpv_bin", None), self.animejanai_root) or self.mpv_bin
        if self.rife_backend == "animejanai":
            if not self.animejanai_root:
                raise RuntimeError(
                    "--rife-backend=animejanai requires an mpv-AnimeJaNai install "
                    "(set --animejanai-path or ANIMEJANAI_HOME)")
            animejanai_mpv = os.path.join(self.animejanai_root, "mpv.exe")
            self.rife_mpv_bin = animejanai_mpv if os.path.isfile(animejanai_mpv) else self.mpv_bin
            if not getattr(args, "player_mpv_bin", None):
                self.player_mpv_bin = self.rife_mpv_bin
            assert mpv_binary_exists(self.rife_mpv_bin), f"mpv binary not found: {self.rife_mpv_bin}"
            assert mpv_binary_exists(self.player_mpv_bin), f"mpv binary not found: {self.player_mpv_bin}"
            slot = self.animejanai_slot if self.animejanai_upscale else None
            self.animejanai_conf, rife_model, profile_name = create_animejanai_conf(
                self.animejanai_root, max(1, self.interpolation_multiplier), slot=slot)
            self.animejanai_profile = profile_name
            print(f"RIFE backend: animejanai ({self.animejanai_root})")
            if profile_name:
                print(f"  upscale profile: slot {slot} ({profile_name}), rife x{self.interpolation_multiplier}")
                slots = animejanai_slot_names(self.animejanai_root)
                if slots:
                    print("  available profiles: " + ", ".join(f"{n}={v or '(unnamed)'}" for n, v in sorted(slots.items())))
            else:
                print(f"  rife x{self.interpolation_multiplier}, model {rife_model} (no upscaling)")
            print(f"  headless/player mpv: {self.rife_mpv_bin}")
            print(f"  animejanai gpu: {self.animejanai_gpu if self.animejanai_gpu is not None else 'unpinned'}")
            print(f"  nunif gpu: {getattr(args, 'gpu', None)}")
            print(f"  conf: {self.animejanai_conf}")
        else:
            self.animejanai_profile = None
            self.rife_backend = "vapoursynth"
            assert load_rife_config( getattr(args, "rife_config_path", r"C:\Users\%username%\source\repos vs\rifef_\rifef_\folders.ini"), self.interpolate_conf_map)
            self.vsScriptPath = os.getenv("vsScriptPath")
            os.environ["RIFE_PLAYER_MULTIPLIER"] = str(self.interpolation_multiplier)
            os.environ["vs_output_pixel_format"] = self.output_pixel_format
            print(f"RIFE backend: vapoursynth ({self.vsScriptPath})")

        self.using_interpolator = args.output_mode == "hls_ffmpeg" and self.interpolation_multiplier > 1
        self.vapoursynth_buffer_frames = (4,4)
        self.interpolate_started = Future()
        #####
        
        # single ffmpeg decoder
        self.ffmpeg_decoder_audio_pipe = f'\\\\.\\pipe\\iw3_ffmpeg_audio_decode_pipe___{pipe_id}'
        self.ffmpeg_decoder_video_pipe = f'\\\\.\\pipe\\iw3_ffmpeg_video_decode_pipe___{pipe_id}'
        self.ffmpeg_decoder_process = None
        #####
        
        # audio
        self.audio_sample_rate=48000
        self.audio_channels=2
        self.audio_bits_per_sample=16
        self.audio_bytes_per_sample = self.audio_bits_per_sample // 8
        self.audio_bytes_per_second = self.audio_sample_rate * self.audio_channels * self.audio_bytes_per_sample
        self.audio_bytes_per_sample_and_channel = self.audio_channels * self.audio_bytes_per_sample
        # Bytes the player's lavf audio demuxer probes before starting. The audio
        # pipe is primed with 1.5 s of data (see encoder()), so this must stay
        # well below that or mpv deadlocks waiting for more audio (which is only
        # written per video frame).
        self.audio_pipe_probe_size = 65536
        self.dec_accumulator = DecimalAccumulator(target=self.audio_bytes_per_sample_and_channel)

        # fps_o = self.get_output_fps()
        audio_fps = self.fps#self.get_output_fps()#(fps_o * self.interpolation_multiplier) if self.using_interpolator > 1 else fps_o#self.get_output_fps()
        samples_per_frame = self.audio_sample_rate / audio_fps
        self.audio_bytes_per_frame = samples_per_frame * self.audio_channels * self.audio_bytes_per_sample
        # self.audio_dec, self.audio_int = math.modf(self.audio_bytes_per_frame)

        self.audio_dec = self.audio_bytes_per_frame % self.audio_bytes_per_sample_and_channel
        self.audio_int = round(self.audio_bytes_per_frame - self.audio_dec)
        # self.last_extra_audio_frame = 0#time.time()
        
        if self.safe_audio_mode:
            t = time.time()
            self.audio_buffer_cur_pos =  ThreadSafeValue[int](0)
            self.audio_buffer =  load_audio_to_pcm16(self.input_file, self.audio_sample_rate, self.audio_channels)
            print(f"Getting raw audio data took {time.time() -t:4.3f} secs, size: {len(self.audio_buffer)/(1000*1000):4.3f} MB")
        ####
        
        round_fps = round(self.get_output_fps())
        # audio_buffer_frames_n = self.audio_sample_rate / round_fps
        encode_queue_size = 10
        self.decode_audio_queue = StoppableQueue(maxsize=round(round_fps*1))
        self.decode_video_queue = StoppableQueue(maxsize=round_fps-encode_queue_size)
        self.encode_video_queue = queue.Queue(maxsize=encode_queue_size) #1 because otherwise interpolation will cause audio shift, bigger number causes desync with ytdlp also
        # self.interpolate_output_queue = queue.Queue(maxsize=10)
        self.interpolate_input_queue =  queue.Queue(maxsize=10)
        
        # self.audio_buffer = ThreadSafeByteFIFO()

        self.rgb_video_frame_size = self.width*self.height*3
        self.audio_thread = threading.Thread(target=lambda: 1)
        self.video_thread = threading.Thread(target=lambda: 1)
        self.interpolate_thread = threading.Thread(target=lambda: 1)
        self.pipe = None
        self.interpolate_output_pipe_handle = None

        self.seeking_flag = ThreadSafeValue[bool](False)
        # self.queue_audio_drop_frame = ThreadSafeValue[int](0)
        self.__seek_start_time = 0
        self.__stop_all = False
        self._last_playback_time = 0
        self.__decoder_frame_number = 0
        
        # self.decoded_audio_frames_n = ThreadSafeValue[int](0)
        # self.decoded_video_frames_n = ThreadSafeValue[int](0)
        # self.emergency_video_frame = None
        # self.emergency_audio_frame = None
        
        #   yt-dlp -f [format_code] -g [URL]
        self.keyframes =  get_keyframes(self.input_file) if not self.using_ytdlp else []#self.input_file if not self.using_ytdlp else video_fmt["url"])


        # self.output_dir =os.path.join(os.path.expandvars("%APPDATA%"), output_dir)# os.path.abspath(output_dir)
        self.output_dir =  os.path.abspath(output_dir)
        self.init_dir()

        print("Outdir", self.output_dir)

        # # self.pixel_format = get_video_pixel_format_ffprobe(self.input_file)

        self.running = False

        if args.device.type == "cuda":
            self.cuda_stream = torch.cuda.Stream(device=args.device)
        else:
            self.cuda_stream = None

        self.c = Counter()

        self.seg_delta = None
        self.is_paused = False
        self.last_req_seg_n = 0
        self.newest_seg_n = 0

        def toggle_print_debug(): 
            self.print_debug()
            self.b_print_debug = not self.b_print_debug

        bindings = [["window + f11", None, lambda:self.seek(get_number()), False],
                    ["window + f2", None, toggle_print_debug, False],
                    ["window + f3", None, self.stop_all, False]
                    ]
        register_hotkeys(bindings)
        start_checking_hotkeys()
        
        def test():
            sid = 1
            while 1:
                time.sleep(1)
                perc = random.uniform(0, 80)
                print("----> seeking", perc, " ---")
                self.seek(perc)
                # set_track_by_id("sub", sid, self.decode_video_mpv_ipc_pipe_name)
                # sid+=1
        #threading.Thread(target=test, daemon=True).start()
        if self.args.output_mode =="hls_ffmpeg":
            self.httpd = start_http_server(self.output_dir, self)
    
        def start_seekbar():
            self.seek_bar_gui = SeekBarApp(port=self.args.port,
                                           get_info_fun=lambda: {"playback_time": self._last_playback_time,
                                                                 "duration": self.video_duration,
                                                                 "lambda": True},
                                           seek_fun=lambda perc: self.seek(perc),
                                           seek_relative_fun = lambda change: self.seek_relative(change)
                                           )
            
        threading.Thread(target=start_seekbar, daemon=True).start()
        
    def seek_relative(self, change_seconds):
        seek_time = self._last_playback_time  + change_seconds
        if len(self.keyframes):
            self.seek_to_closest_keyframe(seek_time)
            # if  self.using_ytdlp:
        else:
            self.__seek(seek_time)
            
    def seek(self, percentage):
        if not percentage: return
        if len(self.keyframes): #means we have a file, either downloaded or not
            self.seek_perc_at_keyframe(percentage)
        else:
        # if self.using_ytdlp:  and not len(self.keyframes):
            seek_time = (percentage/100)*self.video_duration
            self.__seek(seek_time)
    
    def get_output_fps(self):
        if self.using_interpolator:
            return self.fps * self.interpolation_multiplier 
        else:
            return self.fps
    def has_stopped(self): return self.__stop_all
    
    def print_debug(self):
        str_ =  f"q->  da: {self.decode_audio_queue.qsize():3d} dv: {self.decode_video_queue.qsize():3d} "
        str_ += f"ii: {self.interpolate_input_queue.qsize():3d} ev: {self.encode_video_queue.qsize():3d} "
        # str_ += f"ev: {self.encode_video_queue.qsize()} "
        # str_ += f"| v: {self.decoded_video_frames_n} a: {self.decoded_audio_frames_n} | "
        str_ += f"| v: {self.decode_video_queue.get_put_count()} a: {self.decode_audio_queue.get_put_count()} | "
        
        self.c.tick(str_)

    def check_segment_delta(self):
        while not self.__stop_all:
            if self.args.output_mode == "hls_ffmpeg":
                self.newest_seg_n = get_most_recent_seg_n(self.output_dir)

                if self.newest_seg_n is not None and self.last_req_seg_n is not None:
                    self.seg_delta = self.newest_seg_n - self.last_req_seg_n

                    if self.seg_delta >= self.seg_delta_pause_thres:
                        print("- Pausing", self.seg_delta, " -")
                        self.is_paused = True
                        # pause_unpause('pause', self.encode_mpv_pipe_name)
                    else:
                        print("- Resuming", self.seg_delta, " -")
                        self.is_paused = False
                        # pause_unpause('unpause', self.encode_mpv_pipe_name)
            for x in range(10):
                time.sleep(0.1)
                if self.__stop_all: break
                
    def check_playback_time(self):
        while not self.__stop_all:
            # if not self.seeking_flag.get() and (self.decode_video_mpv_ipc_pipe_name or self.use_single_ffmpeg_decoder):
            if self.decode_video_mpv_ipc_pipe_name or self.use_single_ffmpeg_decoder:
                self._last_playback_time = self.get_playback_time() or 1
            for x in range(10):
                time.sleep(0.1)
                if self.__stop_all: break

    def get_last_peek_sizes(self):
        return {e: self.last_peeked_pipe_sizes[getattr(self, e)]/(1000*1000) for e in ["audio_pipe", "video_pipe", "out_audio_pipe", "out_video_pipe"]}

    def init_dir(self):
        def try_del():
            try: shutil.rmtree(self.output_dir)
            except Exception as e:  print("Error cleaning up:", e)
                
        while os.path.isdir(self.output_dir):#or len(os.listdir(self.output_dir)):
            print("Wait for delete")
            try_del()
            time.sleep(0.01)
        os.makedirs(self.output_dir, exist_ok=True)

    def seek_to_closest_keyframe(self, target_time):
        if target_time is None:
            print("no time provided")
            return
    
        closest_keyframe = min(self.keyframes, key=lambda x: abs(x - target_time))
        closest_index = self.keyframes.index(closest_keyframe)
        
        print(f"Target time: {target_time}, Closest keyframe: {closest_keyframe}, Index: {closest_index}")
        self.__seek(closest_keyframe)

    def get_keyframe_at_perc(self, perc):
        def get_element_at_percentage(percentage, lst):
            factor = len(lst) * percentage / 100
            index = round(factor)
            index = max(0, min(index, len(lst) - 1))
            return lst[index], index#, factor, index

        target_time, index = get_element_at_percentage(perc, self.keyframes)
        return target_time, index
    
    def seek_perc_at_keyframe(self,perc ):
        if perc == None :
            print("no percentage provided")
            return 
        target_time, index = self.get_keyframe_at_perc(perc)
        print("%", perc,  "target_time", target_time, "index", index)
        self.__seek(target_time)

    def get_playback_time(self): 
        if self.use_single_ffmpeg_decoder:
            return (self.__seek_start_time or 0) + self.__decoder_frame_number / self.fps
        else:
            return get_property_partial("playback-time", self.decode_video_mpv_ipc_pipe_name)

    def print_data(self):
        qs = self.queue_sizes()
        print(f"------> {qs} | v: {self.decode_video_queue.get_put_count()} a: {self.decode_audio_queue.get_put_count()} <-------")

    def queue_sizes(self):
        return  self.decode_video_queue.qsize(),self.decode_audio_queue.qsize()

    def empty_stdout(self, proc: subprocess.Popen):
        stdout_handle = win32file._get_osfhandle(proc.stdout.fileno())
        av_bytes = float("inf")
        while av_bytes:
            data = win32pipe.PeekNamedPipe(stdout_handle, 0)
            av_bytes = data[1]
            if av_bytes:
                print(f"dumping {av_bytes} from proc")
                chunk = read_frame_of_size(stdout_handle, av_bytes, av_bytes)

    def stop_all(self):
        self.__stop_all = True
        if self.use_single_ffmpeg_decoder:
            self.stop_ffmpeg_decoder()
        else:
            if not self.safe_audio_mode:
                self.quit_audio_decode_mpv()
            self.quit_video_decode_mpv()
            


        for qq in [self.decode_audio_queue, self.decode_video_queue, self.encode_video_queue, self.interpolate_input_queue]:
            while qq.qsize(): qq.get()
        
        self.quit_encode_mpv()
        if self.using_interpolator: self.stop_interpolator()
        
        for t_name in ["encode_thread", "audio_thread","video_thread", "interpolate_thread", "segment_thread"]:
            thread_ : threading.Thread = getattr(self, t_name, None)
            if thread_ and thread_.is_alive():
                print(f"Joining {t_name} ")
                thread_.join()
        print("---> Everthing stopped")

    def __seek(self, time_):
        if self.seeking_flag.get():
            print("Already seeking.. aborting")
            return
        sl= 0.1
        self.__seek_start_time = time_
        self.seeking_flag.set(True)
        self.new_frames_flag = Future()
        if self.use_single_ffmpeg_decoder:
            pause_unpause("pause", self.encode_mpv_ipc_pipe_name)
            
            # for q in self.decode_video_queue,self.decode_audio_queue: 
            #     while not q.full(): 
            #         time.sleep(0.1)
            #         print("waiting for queues to be full",self.decode_video_queue.qsize(),self.decode_audio_queue.qsize() )        
            # print("queues are full") 
            self.decode_audio_queue.stop()
            self.decode_video_queue.stop()
            self.stop_ffmpeg_decoder()
            time.sleep(0.1)
            # time.sleep(1)
            if self.audio_thread.is_alive(): self.audio_thread.join()
            if self.video_thread.is_alive(): self.video_thread.join()
            
            self.ffmpeg_decoder_thread = threading.Thread(target=self.ffmpeg_decoder, daemon=True)
            self.ffmpeg_decoder_thread.start()   
            self.new_frames_flag.result()
            # self.new_frames_flag = None
            pause_unpause("unpause", self.encode_mpv_ipc_pipe_name)

        else:
            # for p in self.decode_video_mpv_ipc_pipe_name,self.decode_audio_mpv_ipc_pipe_name: pause_unpause("pause", p)
            # time.sleep(0.1)
            pipes = self.decode_video_mpv_ipc_pipe_name,#self.decode_audio_mpv_ipc_pipe_name,
            


            print("killing audio decode mpv..")
            if not self.safe_audio_mode:
                self.quit_audio_decode_mpv()
                self.audio_thread.join()
            else:
                position_in_bytes = self.__seek_start_time * self.audio_sample_rate * self.audio_channels * self.audio_bytes_per_sample
                position_in_bytes  =  (position_in_bytes // self.audio_bytes_per_sample_and_channel) * self.audio_bytes_per_sample_and_channel
                self.audio_buffer_cur_pos.set(round(position_in_bytes))
                
            
            if self.restart_mpv_decode_on_seek:
                print("killing video decode mpv..")
                self.quit_video_decode_mpv()
                self.video_thread.join()
            else:
                print("Pausing decoders..")
                # self.seeking_flag.set(True)
                for p in pipes:
                    pause_unpause("pause", p)
                    
                #time.sleep(sl)

                # print("Emptying queues..")

                # for q in self.decode_video_queue,self.decode_audio_queue:
                #     while q.qsize(): q.get()

                time.sleep(sl)
                print("Seeking..",)
                # seek_absolute(time_, self.decode_audio_mpv_ipc_pipe_name)
                seek_absolute(time_, self.decode_video_mpv_ipc_pipe_name)
                time.sleep(sl)
                print("Unpausing" )
                for p in pipes:
                    pause_unpause("unpause", p)
            # self.seeking_flag.set(False)
            
            if self.restart_mpv_decode_on_seek:
                self.video_thread = threading.Thread(target=self.video_decoder, daemon=True)
                self.video_thread.start()
            if not self.safe_audio_mode:
                self.audio_thread = threading.Thread(target=self.audio_decoder, daemon=True)
                self.audio_thread.start()
        threading.Timer(.1, lambda: self.seeking_flag.set(False)).start()
        
    def quit_audio_decode_mpv(self):
        res = send_cmd({  "command": ["quit" ]  }, self.decode_audio_mpv_ipc_pipe_name )
        try: self.decode_audio_mpv_proc.stdout.close()
        except Exception as e:print("Error closing decode audio mpv stdout handle", e)

    def quit_video_decode_mpv(self):
        res = send_cmd({  "command": ["quit" ]  }, self.decode_video_mpv_ipc_pipe_name )
        try: self.decode_video_mpv_proc.stdout.close()
        except Exception as e:print("Error closing decode video mpv stdout handle", e)
        
    def quit_encode_mpv(self):
        self.decode_audio_queue.put(None)
        self.decode_video_queue.put(None)
        res = send_cmd({  "command": ["quit" ]  }, self.encode_mpv_ipc_pipe_name )
        time.sleep(.1)
        def close_stdin():
            try:  self.encode_process.stdin.close()
            except Exception as e:print("Error closing encode stdin handle", e)
        def close_pipe():
            try: win32file.CloseHandle(self.pipe)
            except Exception as e:print("errror", e)
        
        threading.Timer(.1, close_stdin ).start()
        t = threading.Timer(.2, close_pipe )
        t.start()
        t.join()
        self.encode_process.wait()
        for q in [self.decode_audio_queue,self.decode_video_queue]: 
            while q.qsize(): q.get()

    def stop_interpolator(self):
        send_cmd({  "command": ["quit" ]  }, self.interpolate_ipc_control_pipe )
        self.interpolate_input_queue.put(None)
        if self.interpolate_process:
            try:
                def close_stdin():
                    try: self.interpolate_process.stdin.close()
                    except Exception as e:print("Error closing encode stdin handle", e)
                def close_pipe():
                    try: win32file.CloseHandle(self.interpolate_output_pipe_handle)
                    except Exception as e:print("errror", e)
                    
                threading.Timer(.1, close_stdin ).start()
                t = threading.Timer(.2, close_pipe )
                t.start()
                t.join()

                
                # self.interpolate_process.terminate()
                for _ in range(10):  
                    if self.interpolate_process.poll() is not None:
                        break
                    time.sleep(0.1)
            
                # if self.process.poll() is None:
                #     self.process.kill()
            except:
                pass
        
        while not self.encode_video_queue.empty():
            try:  self.encode_video_queue.get_nowait()
            except queue.Empty:  break
            
        if self.interpolate_thread.is_alive():
            self.interpolate_thread.join()

    def safe_audio_decoder(self):

        try:
            print("safe_audio_decoder started ")

            while not self.__stop_all:
                time.sleep(0.001)
                # self.sync_queue.get()
                emission, current_total = self.dec_accumulator.add_number(self.audio_dec)
                audio_s = self.audio_int+(emission)
                assert audio_s % self.audio_bytes_per_sample_and_channel == 0

                cur_pos = self.audio_buffer_cur_pos.get()
                chunk = self.audio_buffer[cur_pos: cur_pos+audio_s]
                cur_pos+= audio_s # read_frame_of_size(self.decode_audio_mpv_proc.stdout, audio_s, audio_s)
                self.audio_buffer_cur_pos.set(cur_pos)
                if not chunk:
                        print("No data from mpv audio decoder, end of file?")
                        break
                le = len(chunk)
                assert le == audio_s
                # self.decoded_audio_frames_n.increment()
                return self.decode_audio_queue.put(chunk)
                

            # print(f"Audio: Received {len(self.audio_buffer)/1_000_000} MB {self.decode_audio_mpv_proc.poll()}")

        except Exception as e:
            print(f"Error safe_audio_decoder loop: {e}")
            return None
        finally:
            print("Mpv audio decoder ended")

    def audio_decoder(self):
        """Spawn MPV instance for audio decoding."""

        pipe_id = str(uuid.uuid4())[:8]
        self.decode_audio_mpv_ipc_pipe_name = f'\\\\.\\pipe\\iw3_decode_audio_mpv_ipc_pipe___{pipe_id}'
        input_ = self.yt_dlp_info["best_audio_fmt"]["url"] if self.using_ytdlp and 0 else self.input_file
        
        audio_args =  [
            self.mpv_bin,
            input_,
            '--no-config',
            "--hwdec=d3d11va",
            "--hwdec-codecs=all",
            "--vo=gpu-next",
            "--video-sync=audio",
            "--hr-seek-framedrop=no",
             f"--hr-seek={'yes' if self.using_ytdlp or 1 else 'no'}",
            # f"--start={self.__seek_start_time}",
            "--pause=yes",
            # "--oacopts=ar=44100,ac=2",  # Sample rate: 44.1kHz, Channels: 2 (stereo)
            f"--af=format=srate={self.audio_sample_rate}",  # ,ac={self.audio_channels}",
            "--of=s16le",
            "--oac=pcm_s16le",
            "-o",
            "-",  # Output to stdout
            "--input-ipc-server=" + self.decode_audio_mpv_ipc_pipe_name,
            f"--msg-level=all={self.mpv_log_levels['audio_decode']}",
            *([f'--ytdl-format={self.yt_dlp_info["best_audio_fmt"]["format_id"]}', ] if self.using_ytdlp else [])

        ]
        try:
            print("Starting audio MPV instance...")
            self.decode_audio_mpv_proc = subprocess.Popen(
                audio_args,
                stdout=subprocess.PIPE,
                # stderr=subprocess.PIPE,,
                bufsize=math.ceil(self.audio_bytes_per_frame)
            )
            self.__ipc_mpv_seek(self.decode_audio_mpv_ipc_pipe_name)

            print("Audio MPV instance started successfully!")
        except FileNotFoundError:
            print("Error: MPV not found. Please install MPV and ensure it's in your PATH")
            return None
        
        self.audio_decoder_loop()
        
    def get_decoded_audio_frame(self, src):
        emission, current_total = self.dec_accumulator.add_number(self.audio_dec)
        audio_s = self.audio_int+(emission)
        assert audio_s % self.audio_bytes_per_sample_and_channel == 0

        chunk = read_frame_of_size(src, audio_s, audio_s)
        if not chunk:
                print("No data from mpv audio decoder, end of file?")
                return False
        le = len(chunk)
        assert le == audio_s

        put_in_queue  = self.decode_audio_queue.put(chunk)
        # if put_in_queue:
        #     self.decoded_audio_frames_n.increment()
        return put_in_queue
        
        
    
    def audio_decoder_loop(self, src):
        src = src or self.decode_audio_mpv_proc.stdout

        try:
            while not self.__stop_all:
                # self.sync_queue.get()
                if not self.get_decoded_audio_frame(src):
                    break
            # print(f"Audio: Received {len(self.audio_buffer)/1_000_000} MB {self.decode_audio_mpv_proc.poll()}")

        except Exception as e:
            print(f"Error MPV audio loop: {e}")
            return None
        finally:
            print("Mpv audio decoder ended")
    
    def video_decoder(self):
        
        pipe_id = str(uuid.uuid4())[:8]

        self.decode_video_mpv_ipc_pipe_name =  f'\\\\.\\pipe\\iw3_decode_video_mpv_ipc_pipe___{pipe_id}'
        input_ = self.yt_dlp_info["best_video_fmt"]["url"] if self.using_ytdlp and 0 else self.input_file

        video_args = [ 
            self.mpv_bin, input_, '--no-config',
            # f"--start={self.__seek_start_time if self.restart_mpv_decode_on_seek else 0}",  
            "--pause=yes",
            *([f"--sid={self.subtitle_id}", "--vf=sub"] if self.subtitle_id != None else  []),
             f"--hr-seek={'yes' if self.using_ytdlp else 'no'}",
            "--ovc=rawvideo",
            f"--vf=format=fmt=rgb24",  # ,fps={self.fps}",
            "--of=rawvideo",  
            "--input-ipc-server=" + self.decode_video_mpv_ipc_pipe_name,
            "-o", "-",
            f"--msg-level=all={self.mpv_log_levels['video_decode']}",
            *([f'--ytdl-format={self.yt_dlp_info["best_video_fmt"]["format_id"]}'] if self.using_ytdlp else [])
        ]
        
        # video_args = [
        #     self.ffmpeg_bin,
        #     '-i', input_,
        #     '-ss', str(self.__seek_start_time) if not self.restart_mpv_decode_on_seek else '0',
        #     '-an',  # no audio
        #     '-sn',  # no subtitles (we'll handle them separately)
        #     '-vcodec', 'rawvideo',
        #     '-pix_fmt', 'rgb24',
        #     '-f', 'rawvideo',
        #     '-',
        #     '-loglevel', self.ffmpeg_log_levels['video_decode'],
        # ]
        # # Add subtitle handling if needed
        # if self.subtitle_id != None:
        #     video_args.extend([
        #         '-vf', f'subtitles={input_}:si={self.subtitle_id}'
        #     ])

        # # Add ytdlp format selection if using ytdlp
        # if self.using_ytdlp:
        #     video_args.extend([
        #         '-format_id', self.yt_dlp_info["best_video_fmt"]["format_id"]
        #     ])
        
        print("Starting video MPV instance...")
        self.decode_video_mpv_proc = subprocess.Popen(
            video_args,
            stdout=subprocess.PIPE,
            # stderr=subprocess.PIPE,
            bufsize=self.rgb_video_frame_size
        )
        self.__ipc_mpv_seek(self.decode_video_mpv_ipc_pipe_name, 0.1) #mpv will seek backwards to the closest keyframe so add +0.1 to the time
        
        print("Video MPV instance started successfully!")
        
        self.video_decoder_loop()

    def get_decoded_video_frame(self, src):
        if self.new_frames_flag != None and not self.new_frames_flag.done():
            # for x in range(3):
            #     time.sleep(1)
            #     print("Setting self.new_frames_flag result", self.decode_audio_queue.qsize(),self.decode_video_queue.qsize())
            self.new_frames_flag.set_result(1)

        data = read_frame_of_size(src, self.rgb_video_frame_size, self.rgb_video_frame_size )
        if not data:
            print("No data from mpv video decoder, end of file?")
            return False
        framergb = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width, 3))

        # if not framergb.flags.writeable:
        #     framergb = copy.deepcopy( framergb)#.copy()  # Create a writable copy

        frame_buffer = torch.from_numpy(framergb)

        if self.cuda_stream is not None:
            with torch.cuda.stream(self.cuda_stream):
                frame = frame_buffer.to(self.args.device)
                frame = frame[:, :, 0:3][:, :, (2, 1, 0)].permute(2, 0, 1).contiguous() / 255.0
                self.cuda_stream.synchronize()
        else:
            frame = frame_buffer.to(self.args.device)
            frame = frame[:, :, 0:3][:, :, (2, 1, 0)].permute(2, 0, 1).contiguous() / 255.0

        
        
        put_in_queue =  self.decode_video_queue.put(frame)
        if put_in_queue:
            self.__decoder_frame_number +=1
            # self.decoded_video_frames_n.increment()
        return put_in_queue

    def video_decoder_loop(self, src=None):
        src = src or self.decode_video_mpv_proc.stdout
        try:

            while not self.__stop_all:
                while self.is_paused:
                    time.sleep(0.1)
                # self.signal_audio_thread()
                if not self.get_decoded_video_frame(src):
                    break

        except Exception as e:
            print(f"Video read error: {e}")

    def ffmpeg_decoder(self):
        size = self.rgb_video_frame_size
        self.audio_pipe = win32pipe.CreateNamedPipe(
            self.ffmpeg_decoder_audio_pipe,
            win32pipe.PIPE_ACCESS_DUPLEX, #| win32file.FILE_FLAG_OVERLAPPED,
            win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_READMODE_BYTE | win32pipe.PIPE_WAIT,
            2, size, size, 0, None
        )
        
        self.video_pipe = win32pipe.CreateNamedPipe(
            self.ffmpeg_decoder_video_pipe,
            win32pipe.PIPE_ACCESS_DUPLEX, #| win32file.FILE_FLAG_OVERLAPPED,
            win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_READMODE_BYTE | win32pipe.PIPE_WAIT,
            2, size, size, 0, None
        )
        
        video_input = self.yt_dlp_info["best_video_fmt"]["url"] if self.using_ytdlp else self.input_file
        audio_input = self.yt_dlp_info["best_audio_fmt"]["url"]  if self.using_ytdlp and self.yt_dlp_info["best_audio_fmt"] else None#self.input_file

        codec_map = { 16: 'pcm_s16le', 24: 'pcm_s24le',  32: 'pcm_s32le' }
        seek_time = self.__seek_start_time+.1
        
        vf_video_args = []
        
        subtitle_file = None
        if self.args.subtitle != None:
            if os.path.isfile(self.args.subtitle):
                subtitle_file = self.args.subtitle
            else:
                subtitle_file = extract_subtitles(self.input_file, stream_index=self.args.subtitle )
                
            if os.path.isfile(subtitle_file):
                shutil.copy(subtitle_file,  os.path.join(os.getcwd(), "subtitle.srt" ))
                vf_video_args.append(f'subtitles=subtitle.srt')
            else:
                print("Failed to get subtitle with id from file", self.args.subtitle)
               
        v_seek_args = ["-ss",  str(seek_time) ] if self.__seek_start_time != 0 else []
        v_seek_args_2 = []
        if subtitle_file and self.__seek_start_time != 0:
            v_seek_args_2 = v_seek_args[:]
            v_seek_args.insert(2, '-copyts')
        
        audio_input_args = ( (["-ss",  self.__seek_start_time ] if self.__seek_start_time != 0 else []) + ['-i', audio_input]) if audio_input else []
        
        if self.args.max_input_fps:
            vf_video_args.insert(0, f"fps={self.args.max_input_fps}")
            
        if len(vf_video_args): vf_video_args.insert(0, "-vf")
        audio_stream_index = 0 #to do add ass arg
        ffmpeg_cmd = [
            'ffmpeg',
            # "-t", "10",
            *audio_input_args,
            *v_seek_args,
            '-i', video_input,
            *v_seek_args_2,
            
            '-map', f'{1 if audio_input else 0}:v',  # Process video only
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24',
            '-f', 'rawvideo', '-y', 
            *vf_video_args,
            self.ffmpeg_decoder_video_pipe,
            
            '-map', f'0:a:{audio_stream_index}',  # Process audio only
            '-acodec', codec_map[self.audio_bits_per_sample],
            '-ac', str(self.audio_channels),
            '-ar', str(self.audio_sample_rate),
            '-f', 's16le', '-y',
            self.ffmpeg_decoder_audio_pipe,
            
            "-loglevel",  self.mpv_log_levels["video_decode"]
        ]
        cmd_str = " ".join(ffmpeg_cmd)
        print("Ffmpeg decoder cmd\n",cmd_str, "\n")
        
        print("Starting ffmpeg decoder instance...")
        self.ffmpeg_decoder_process = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            # stdout=subprocess.PIPE,
            # stderr=subprocess.PIPE,
            # bufsize=self.rgb_video_frame_size
        )
        win32pipe.ConnectNamedPipe(self.video_pipe, None)
        win32pipe.ConnectNamedPipe(self.audio_pipe, None)
        self.__decoder_frame_number = 0
        self.decode_video_queue.reset_event()
        self.decode_audio_queue.reset_event()
        from types import SimpleNamespace

        obj = SimpleNamespace(video_queued=False, audio_queued=False)

        info = None
        try:
            while not self.__stop_all:
                while self.is_paused:
                    time.sleep(0.1)
                # self.signal_audio_thread()
                obj.video_queued, obj.audio_queued = False, False
                obj.video_queued =  self.get_decoded_video_frame(self.video_pipe)
                obj.audio_queued =  self.get_decoded_audio_frame(self.audio_pipe)
                info =f"{self.decode_video_queue.get_put_count()} {self.decode_audio_queue.get_put_count()} {obj.video_queued} {obj.audio_queued}" 

                # print("info", info)
                if not obj.video_queued or not obj.audio_queued:
                    print("Breaking out of ffmpeg loop")
                    break

                    
        except Exception as e:
            print(f"Error ffmpeg decoder loop: {e}")
        # finally:
        try:
            if obj.video_queued and not obj.audio_queued:
                print("\n-------> Adding Extra audio frame\n")
                self.decode_video_queue.get()
                self.decode_video_queue.put_count.decrement()
                obj.audio_queued = True
            elif not obj.video_queued and obj.audio_queued:
                print("\n-------> Adding Extra video frame\n")
                self.decode_audio_queue.get()
                self.decode_audio_queue.put_count.decrement()
                obj.video_queued = True
            if not (obj.audio_queued and obj.video_queued or not obj.audio_queued and not obj.video_queued):
                print("Fail to sync queues")
                self.stop_all()
        except Exception as e:
            print("Error syncing queues", e)

        print(f"\nffmpeg decoder loop broke, {info}\n" )
            # break
            # print("ffmpeg decoder ended")
        # self.video_thread = threading.Thread(target=self.video_decoder_loop, args=(self.video_pipe,), daemon=True)
        # self.audio_thread = threading.Thread(target=self.audio_decoder_loop, args=(self.audio_pipe,), daemon=True)
        # self.video_thread.start()
        # self.audio_thread.start()
        # self.video_thread.join()
        # self.audio_thread.join()
              
    def stop_ffmpeg_decoder(self):
        print("Stopping ffmpeg decoder")
        self.decode_audio_queue.stop()
        self.decode_video_queue.stop()
        for pp in self.video_pipe, self.audio_pipe:
            def close_ffmpeg_decode_task(pipe = pp):
                win32file.CloseHandle(pipe)
            threading.Thread(target=close_ffmpeg_decode_task, daemon=True).start()
        try:
            self.ffmpeg_decoder_process.stdin.write(b"q\n")
            self.ffmpeg_decoder_process.stdin.flush()
        except Exception as e:
            print("Error flushing ffmpeg stdin")
        # time.sleep(0.1)
        self.ffmpeg_decoder_thread.join()

    def __ipc_mpv_seek(self, pipe, offset =0):
        while 1:
            try:
                time.sleep(0.1)
                seek_absolute(self.__seek_start_time+offset, pipe)
                time.sleep(0.1)
                pause_unpause("unpause", pipe)
                break
            except  Exception as e:
                print("Error seeking to start position:", e)

    def signal_audio_thread(self):
        # de =  self.decoded_video_frames_n.get()-self.decoded_audio_frames_n.get()
        de =  self.decode_video_queue.get_put_count()-self.decode_audio_queue.get_put_count()

        self.sync_queue.put(1)
        if de > 2 and self.sync_queue.qsize() < 3:
            self.sync_queue.put(1)
                #  if de > 2 and  time.time() - self.last_extra_audio_frame > 0.1:
                #     self.last_extra_audio_frame = time.time()
                #     for x in range(de+1):
                #         self.sync_queue.put(1)
            print("\r---- sync queue", self.sync_queue.qsize(), " ----", end="")
        # amount = self.interpolation_multiplier if self.interpolation_multiplier > 1 else 1
        # if  1 or self.sync_queue.qsize() < 3:
        # for x in range(de if de > 2 else 1):
        #     self.sync_queue.put(1)
        #     if x > 0:
        #         print("sync queue", x," de:", de, "qs:",self.sync_queue.qsize(), " --")

    def get_encoder_cmd(self, out_width):

        out_fps = self.get_output_fps()# self.fps * self.interpolation_multiplier if self.interpolation_multiplier > 1 else self.fps
        playlist_path = os.path.join(self.output_dir, 'playlist.m3u8')
        segment_pattern_path = os.path.join(self.output_dir, 'segment_%03d.ts')
            
        codec = self.args.video_codec
        

        if self.args.output_mode == "local_mpv":
            buffer_frames = ":".join([str(e) for e in self.vapoursynth_buffer_frames])

            fmt_arg = f"format={self.output_pixel_format}"
            if self.rife_backend == "animejanai" and (self.interpolation_multiplier > 1 or self.animejanai_upscale):
                rife_arg = [f'--vf={self.animejanai_rife_vf(out_format=self.output_pixel_format)}']
            elif self.interpolation_multiplier > 1:
                rife_arg = [f'--vf=vapoursynth=[{self.vsScriptPath}]:{buffer_frames},{fmt_arg}']
            else:
                rife_arg = [f"--vf={fmt_arg}"]
            
            cmd = [
                self.player_mpv_bin,
                "-",
                f"--cache-secs=2", "--cache=yes",
                # r'd:\1.mkv',  
                #"--hwdec=auto-copy",
                #"--hwdec-codecs=all",
                #"--vo=gpu-next",
                "--profile=fast",
                "--video-sync=display-resample",
                '--no-config', 
                f"""--input-conf=C:\\Users\{os.path.expandvars("%username%")}\\AppData\\Roaming\\mpv\\input.conf""",
                "--osc=no",
                "--fs",
                # " --demuxer-lavf-o=thread_queue_size=50000,rtbufsize=20000000,probesize=1KB",
                '--demuxer=rawvideo',
                f'--demuxer-rawvideo-w={out_width}',
                f'--demuxer-rawvideo-h={self.height}',
                '--demuxer-rawvideo-mp-format=bgr24',
                f'--demuxer-rawvideo-fps={out_fps}',
                "--aid=1",
                f'--audio-file={self.encode_mpv_pipe_name}', # Add external audio file
                # The audio is a WAV streamed through a named pipe. Newer mpv
                # builds (e.g. the AnimeJaNai fork) block in
                # avformat_find_stream_info() until "probesize" bytes are
                # buffered; since the audio is only fed per video frame, the
                # default 5 MB probe deadlocks before playback starts.
                f"--demuxer-lavf-probesize={self.audio_pipe_probe_size}",
                *rife_arg,#,format={self.output_pixel_format}',
                # "--video-aspect-override=16:9",
                '--input-ipc-server=' + self.encode_mpv_ipc_pipe_name,
                f"--msg-level=all={self.mpv_log_levels['encode']}",
            ]
            return cmd
        else:
                

            output_hls = True
            
            if self.use_ffmpeg_encoder:
                buf_settings = [
                    "-probesize", "1KB", #"-thread_queue_size", "500000",# "-rtbufsize", "20000000"
                ]
                            
                ofopts = ''
                if not "nvenc" in codec:
                    video_opts = [
                        "-preset", self.args.preset,
                        "-b:v", self.args.video_bitrate
                    ]
                    ofopts = ["-movflags", "+frag_keyframe+empty_moov"]
                else:
                    video_opts = [
                        "-preset", self.args.nvenc_preset,
                        "-rc", "vbr",
                        "-cq", "18",
                        "-b:v", "0",
                        "-bufsize", "20M",
                        #"-profile", "high"
                    ]

                if output_hls:
                    hls_opts = [
                        "-f", "hls",
                        "-hls_time", str(self.ff_hls_time),
                        "-hls_list_size", str(self.ff_hls_list_size),
                        "-hls_flags", "independent_segments+append_list",
                        "-hls_segment_type", "mpegts",
                        "-hls_segment_filename", segment_pattern_path,
                        "-hls_playlist_type", "event"
                    ]
                else:
                    hls_opts = ["-f", "mp4"]

                # Calculate target dimensions for 16:9
                target_aspect = 16 / 9
                current_aspect = out_width / self.height

                if abs(current_aspect - target_aspect) < 1e-6:
                    # Already 16:9 — no padding needed
                    pad_filter = None
                else:
                    # Determine whether to pad vertically (letterbox) or horizontally (pillarbox)
                    if current_aspect > target_aspect:
                        # Too wide → add top/bottom black bars (letterbox)
                        pad_height = int(round(out_width / target_aspect))
                        pad_width = out_width
                        y_offset = (pad_height - self.height) // 2
                        x_offset = 0
                    else:
                        # Too tall → add left/right black bars (pillarbox)
                        pad_width = int(round(self.height * target_aspect))
                        pad_height = self.height
                        x_offset = (pad_width - out_width) // 2
                        y_offset = 0

                    pad_filter = f"pad=width={pad_width}:height={pad_height}:x={x_offset}:y={y_offset}:color=black"
                vf_filters = []
                if pad_filter:
                    vf_filters.append(pad_filter)
                # if self.args.max_input_fps:
                #     vf_filters.append(f"fps={self.args.max_input_fps}")
 
                vf_filters = ["-vf", *vf_filters ] if vf_filters else []
                cmd = [
                    "ffmpeg",
                    *buf_settings,
                    "-i", self.encode_mpv_pipe_name,  # External audio file
                    "-f", "rawvideo",
                    "-pixel_format", self.output_pixel_format if self.using_interpolator else "bgr24",
                    "-video_size", f"{out_width}x{self.height}",
                    "-framerate", str(out_fps),
                    # "-thread_queue_size", "50000",
                    "-i", "-", 
                    "-map", "0:a:0", 
                    "-map", "1:v:0", 
                    "-c:v", self.args.video_codec,
                    "-pix_fmt", "yuv420p",  #important, otherwise will encode in unsupported pi
                    *video_opts,
                    "-g", f"{out_fps*self.ff_hls_time}",
                    "-keyint_min", f"{out_fps*self.ff_hls_time}",
                    "-r", str(out_fps),  # Output framerate
                    "-c:a", "aac",  # Audio codec (adjust as needed)
                    *vf_filters,
                    *hls_opts,
                    *ofopts,
                    "-y",  # Overwrite output file
                    playlist_path if output_hls else f"{self.output_dir}/out_{self.target_time}.mp4",
                    "-loglevel",  self.mpv_log_levels['encode']
                ]


                # Remove empty strings if any
                cmd = [arg for arg in cmd if arg]
            else:
                ofopts = f''
                if not "nvenc" in codec:
                    ovcopts=f"preset={ self.args.preset},b={self.args.video_bitrate}"
                    ofopts =  f'movflags=+frag_keyframe+empty_moov'
                else:
                    ovcopts= ",".join([
                            f"preset={ self.args.nvenc_preset}",
                            "rc=vbr",
                            "cq=18",           # Direct quality control (18 is very high quality)
                            "b=0",           # Required for -cq mode
                            #"maxrate=10M",     # Optional safety net: max bitrate
                            "bufsize=20M",     # Buffer size (2x maxrate)
                            "profile=high"
                        ])
                ofopts = ",".join([
                            # '-f', 'hls',
                            # f"r={out_fps}",
                            f'hls_time={self.ff_hls_time}',
                            f'hls_list_size={self.ff_hls_list_size}',
                            f'hls_flags=independent_segments+append_list',
                            # f'hls_flags=single_file',
                            f'hls_segment_type=mpegts',
                            f'hls_segment_filename={segment_pattern_path}',
                            f'hls_playlist_type=event',
                        ])
                    
                cmd = [
                        self.mpv_bin,
                        "-",
                        f"--cache-secs=2", "--cache=yes",
                        # r'd:\1.mkv',  
                        '--no-config', # Ignore user configurations for predictable behavior in scripts
                        # " --demuxer-lavf-o=thread_queue_size=50000,rtbufsize=20000000,probesize=1KB",
                        '--demuxer=rawvideo',
                        f'--demuxer-rawvideo-w={out_width}',
                        f'--demuxer-rawvideo-h={self.height}',
                        '--demuxer-rawvideo-mp-format=bgr24',
                        f'--demuxer-rawvideo-fps={out_fps}',
                        "--aid=2",
                        f'--audio-file={self.encode_mpv_pipe_name}', # Add external audio file
                        #  '--o=' + f"temp/stream.mpd", # Output file (implicitly overwrites)
                        #  "--of=dash",
                        '--o=' + playlist_path if output_hls else f"{self.output_dir}/out_{self.target_time}.mp4",
                        f'--ovc={self.args.video_codec}',
                        f'--ovcopts={ovcopts}', # Options for the video codec
                        f"--of={'hls' if output_hls else 'mp4'}",
                        f"--vf=format=fmt=yuv420p",  #important 
                        f"--vf=fps={out_fps}",
                        f'--ofopts={ofopts}', # Output format options
                        '--input-ipc-server=' + self.encode_mpv_ipc_pipe_name,
                        f"--msg-level=all={self.mpv_log_levels['encode']}",
                    ]
                cmd_ = " ".join(cmd)
                print("\ncmd", cmd_, "\n")
            return cmd

    def interpolator_feeder(self):
        while not self.__stop_all:
            sbs = self.interpolate_input_queue.get()
            if type(sbs) != torch.Tensor :break
            bgr_data = self.tensor_to_bgr_data(sbs)
            self.interpolate_process.stdin.write(bgr_data)
            
    def interpolator(self):
        
        out_width = self.get_output_width(self.width)
        
        int_frame_size = int(out_width * self.height * 1.5) if self.output_pixel_format == "yuv420p" else out_width * self.height * 3

        try:
            pipe_size = int_frame_size# 1024*1024*1
            self.interpolate_output_pipe_handle = win32pipe.CreateNamedPipe(
                self.interpolate_output_pipe_name,
                win32pipe.PIPE_ACCESS_INBOUND,
                win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_WAIT,
                1,   pipe_size,   pipe_size,  0,   None  # Security attributes
            )
            
            print(f"Created Windows named pipe for output: {self.interpolate_output_pipe_name}")
        except Exception as e:
            print(f"Error creating Windows named pipe: {e}")
        
        buffer_frames = ":".join([str(e) for e in self.vapoursynth_buffer_frames])
        if self.rife_backend == "animejanai":
            rife_filter = self.animejanai_rife_vf(out_format=self.output_pixel_format)
        else:
            rife_filter = f'vapoursynth=[{self.vsScriptPath}]:{buffer_frames},format={self.output_pixel_format}'

        cmd = [
            self.rife_mpv_bin,
            '-',  # Read from stdin
            "--no-config",
            # "--hwdec=auto-copy",
            # "--hwdec-codecs=all",
            # "--vo=gpu-next",
            '--demuxer=rawvideo',
            f'--demuxer-rawvideo-w={out_width}',
            f'--demuxer-rawvideo-h={self.height}',
            '--demuxer-rawvideo-mp-format=bgr24',
            f'--demuxer-rawvideo-fps={self.fps}',
            f'--vf={rife_filter}',
             '--of=rawvideo',  # Output raw video
             '--ovc=rawvideo',  # Raw video codec
            f'--o={self.interpolate_output_pipe_name}',  
            #'--o=test.mp4',  
            # "--vo=no",
            # "--ao=no",
           f"--input-ipc-server={self.interpolate_ipc_control_pipe}",
            f"--msg-level=all={self.mpv_log_levels['interpolate']}"
        ]
        
        try:
            my_env = self.get_interpolation_env()                   
            str_cmd = " ".join(cmd)
            print(f"Starting MPV process with stdin input and named pipe output...\n {str_cmd}\n")

            self.running = True
            self.interpolate_process = subprocess.Popen(    cmd,    stdin=subprocess.PIPE, bufsize=int_frame_size*1,  env=my_env  )

            self.interpolate_started.set_result(True)
            print("Pipe reader thread waiting for connection...")
            win32pipe.ConnectNamedPipe(self.interpolate_output_pipe_handle, None)
            print("Pipe reader thread connected to output pipe")
            while self.running:
                try:
                    # Read processed frame from pipe
                    processed_data = read_frame_of_size(self.interpolate_output_pipe_handle, int_frame_size, int_frame_size)
                    self.encode_video_queue.put(processed_data)
                    # result, processed_data = win32file.ReadFile(self.output_pipe_handle, self.frame_size)
                    continue
                    
                    if len(processed_data) == self.frame_size:
                        # Convert bytes back to numpy array
                        if self.pf == "rgb24":
                            processed_frame = np.frombuffer(processed_data, dtype=np.uint8)
                            processed_frame = processed_frame.reshape((self.height, self.width, 3))
                        elif self.pf == "yuv420p":
                            processed_frame = np.frombuffer(processed_data, dtype=np.uint8)
                            processed_frame = processed_frame.reshape((self.height * 3 // 2, self.width))
                            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_YUV420p2RGB)
                        
                        if self.output_callback:
                            self.output_callback(processed_frame)
                        else:
                            self.interpolate_output_queue.put(processed_frame)#, block=False)
                            
                    else:
                        print(f"Incomplete frame received: {len(processed_data)}/{self.frame_size} bytes")
                        
                except pywintypes.error as e:
                    if e.winerror == 232:  # Pipe is closing
                        print("Pipe reader: Pipe is closing")
                        break
                    else:
                        print(f"Pipe reader error: {e}")
                        break
                except Exception as e:
                    print(f"Unexpected error in pipe reader: {e}")
                    break
                    
        except Exception as e:
            print(f"Error in pipe reader thread: {e}")
        finally:
            try:
                win32file.FlushFileBuffers(self.interpolate_output_pipe_handle)
                win32file.CloseHandle(self.interpolate_output_pipe_handle)
            except:   pass
            self.running = False
                
    def encoder(self):
        print("Encoder started")
        out_width = self.get_output_width(self.width)
        out_fps = self.get_output_fps()
        out_audio_pipe_size = self.audio_bytes_per_second*3 if self.use_ffmpeg_encoder else 1024*1024*1
        if self.using_interpolator:
            out_frame_size = int(out_width * self.height * 1.5) if self.output_pixel_format == "yuv420p" else out_width * self.height * 3
        else:
            out_frame_size = out_width * self.height * 3
        print("Encoder out frame size" , out_frame_size)
        
        self.pipe = win32pipe.CreateNamedPipe(
            self.encode_mpv_pipe_name,
            win32pipe.PIPE_ACCESS_DUPLEX,
            win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_WAIT,
            2, out_audio_pipe_size, out_audio_pipe_size, 0, None
        )
        print(f"Output audio named pipe created: {self.encode_mpv_pipe_name} with size {out_audio_pipe_size} ")
        
        try:

            cmd = self.get_encoder_cmd(out_width)
            
            bufsize = out_frame_size*3 if self.use_ffmpeg_encoder else 1024*1024 #1920*1080 half sbs 48 fps
            #maybe bufsize should be out_frame_size * framerate
            # bufsize = int(out_frame_size  * round(out_fps))
            my_env = self.get_encoder_env()
            
            self.encode_process = subprocess.Popen( cmd, stdin=subprocess.PIPE,
                                                    bufsize= bufsize, env=my_env  )#out_frame_size*3 for interpolation x2
            
            win32pipe.ConnectNamedPipe(self.pipe, None)
            print("Pipe connected")

            header = generate_wav_header( self.audio_sample_rate, self.audio_bits_per_sample,self.audio_channels, 
                                         0x1fffffff)#   # 0x1fffffff otherwise it stops
            # with open("example.wav", "wb") as f: f.write(header)
            
            win32file.WriteFile(self.pipe, header)

            tot_audio_bytes_wr = 0

            def write_audio(src:ThreadSafeByteFIFO):
                emission, current_total = self.dec_accumulator.add_number(self.audio_dec)
                audio_s = self.audio_int+(emission)
                assert audio_s % self.audio_bytes_per_sample_and_channel == 0
                
                audio_data = src.get(audio_s)
                audio_written_bytes = win32file.WriteFile(self.pipe, audio_data)[1]
                return audio_written_bytes

            dummy_audio_data = ThreadSafeByteFIFO()
            dummy_audio_data.put(create_sine_wave_bytes(self.audio_bytes_per_second*3, self.audio_sample_rate))

            frames_written = 0
            ss =  int(self.audio_bytes_per_second*(1.5/(self.interpolation_multiplier if self.using_interpolator and 0 else 1))) 
            # ss = int(self.audio_bytes_per_second*1.8 )
            while tot_audio_bytes_wr < ss:
                wr  = write_audio(dummy_audio_data)
                tot_audio_bytes_wr+=wr
                # print("dummy a", wr, frames_written)
                frames_written+=1

            assert tot_audio_bytes_wr % 4 == 0

            dummy_image = bytearray([128] * out_frame_size)

            dummy_frames_number  = frames_written*(self.interpolation_multiplier if self.using_interpolator and 1 else 1)
            for x in range(dummy_frames_number):
                ret = self.encode_process.stdin.write(dummy_image)
                print(f"{x} dummy v", ret)
            print("Encoder started")

            # de = deque(maxlen=150)
            fn = 0
            while not self.__stop_all:  
                if self.using_interpolator:
                    bgr24_data = self.encode_video_queue.get()
                else:
                    sbs = self.encode_video_queue.get()
                    bgr24_data = self.tensor_to_bgr_data(sbs)
                    # c.ct(1)
                
                bytes_written = 0
                total_bytes = len(bgr24_data)

                while bytes_written < total_bytes:
                    remaining_data = bgr24_data[bytes_written:]
                    written = self.encode_process.stdin.write(remaining_data)
                    bytes_written += written
                # print("v")
                    
                if not self.using_interpolator or fn % self.interpolation_multiplier == 0:
                    # self.signal_audio_thread()
                    # if not self.safe_audio_mode:
                    audio_frame = self.decode_audio_queue.get()
                    # else:
                    #     emission, current_total = self.dec_accumulator.add_number(self.audio_dec)
                    #     audio_s = self.audio_int+(emission)
                    #     assert audio_s % self.audio_bytes_per_sample_and_channel == 0
                    #     audio_frame = self.audio_buffer[self.audio_buffer_cur_pos:self.audio_buffer_cur_pos+audio_s]
                    #     self.audio_buffer_cur_pos += audio_s
                    
                    audio_bytes_written = win32file.WriteFile(self.pipe, audio_frame)[1]
                    assert len(audio_frame) == audio_bytes_written
                    # print("a", audio_bytes_written)
                fn += 1

                # de.append(audio_bytes_written)
                # print("dea", np.mean(de), self.audio_bytes_per_frame)
                
                # time.sleep(0.001) 

            print("Encoder Ended")

        except Exception as e:
            print(f"Encoder error: {e}")
            if self.encode_process:
                self.encode_process.kill()

    def get_encoder_env(self):
        if self.args.output_mode == "local_mpv":
            my_env = self.get_interpolation_env()
        else: my_env = None
        return my_env

    def get_interpolation_env(self):
        if self.rife_backend == "animejanai":
            if getattr(self, "animejanai_gpu", None) is None:
                return None
            my_env = os.environ.copy()
            my_env["CUDA_VISIBLE_DEVICES"] = str(self.animejanai_gpu)
            return my_env
        my_env = os.environ.copy()
        target_env = os.getenv('pythonPath'.upper())
        my_env["PATH"] = f"{target_env};{my_env['PATH']}"
        return my_env

    def tensor_to_bgr_data(self, sbs):
        sbs = (sbs * 255).to(torch.uint8)

        img_np = sbs.detach().cpu().numpy()

                # Permute dimensions from [C, H, W] to [H, W, C]
        img_np = np.transpose(img_np, (1, 2, 0))

                # Convert to uint8 if needed
        if img_np.dtype == np.float32 or img_np.dtype == np.float64:
            bgr_data = (img_np * 255).astype(np.uint8)
        else:
            bgr_data = img_np

        bgr_data = np.ascontiguousarray(bgr_data)
        return bgr_data

    def get_output_width(self, width):
        if self.args.full_sbs:
            frame_width_scale = 2
        elif self.args.rgbd:
            frame_width_scale = 2
        elif self.args.half_rgbd:
            frame_width_scale = 1
        else:
            self.args.half_sbs = True
            frame_width_scale = 1

        width = width * frame_width_scale
        return width

    def animejanai_rife_vf(self, out_format=None):
        """mpv filter chain that runs the AnimeJaNai fork's built-in inference.

        Raw BGR frames are converted to nv12 and uploaded to CUDA because the
        aji filter only accepts hardware frames. The generated conf selects the
        RIFE-only chain or a copy of a user upscale profile (plus RIFE).
        """
        animejanai_dir = os.path.join(self.animejanai_root, "animejanai")
        lib = os.path.join(animejanai_dir, "inference", "aji.dll")
        model_dir = os.path.join(animejanai_dir, "onnx")
        rife_dir = os.path.join(animejanai_dir, "rife")
        vf = ("format=nv12,lavfi=[hwupload_cuda],"
              f'@aji:animejanai:lib="{lib}"'
              f':conf="{self.animejanai_conf}"'
              f':model-dir="{model_dir}"'
              f':rife-model-dir="{rife_dir}"'
              ":slot=1:output-444=no")
        if out_format:
            vf += f",format={out_format}"
        return vf

    def start(self):
        if self.use_single_ffmpeg_decoder:
            self.ffmpeg_decoder_thread = threading.Thread(target=self.ffmpeg_decoder, daemon=True)
            self.ffmpeg_decoder_thread.start()
        else:
            self.audio_thread = threading.Thread(target=self.audio_decoder if not self.safe_audio_mode else self.safe_audio_decoder, daemon=True)
            self.video_thread = threading.Thread(target=self.video_decoder, daemon=True)
            self.audio_thread.start()
            self.video_thread.start()
            
        threading.Thread( target=self.check_playback_time, daemon=True).start()

        if self.using_interpolator:
            self.interpolator_feeder_thread = threading.Thread(target=self.interpolator_feeder, daemon=True)
            self.interpolate_thread = threading.Thread(target=self.interpolator, daemon=True)
            self.interpolator_feeder_thread.start()
            self.interpolate_thread.start()
            self.interpolate_started.result()
            
        self.encode_thread = threading.Thread(target=self.encoder, daemon=True)
        self.encode_thread.start()
            
        if self.args.output_mode == "hls_ffmpeg":
            self.segment_thread = threading.Thread( target=self.check_segment_delta, daemon=True)
            self.segment_thread.start()


from http.server import SimpleHTTPRequestHandler, HTTPServer


class LoggingHTTPRequestHandler(SimpleHTTPRequestHandler):

    def do_GET(self):

        if self.path == '/api/info':
            self.handle_info_api()
            return
        
        print(f"Requested file: {self.path}")  # Log the requested path
        
        if self.path == '/' or self.path == '/index.html':
            self.path = '/index.html'  # This will serve index.html from the output_dir
        
        if self.path.endswith(".ts") and hasattr(self, "vp"):
            self.vp.last_req_seg_n = extract_n(self.path) or 0

        super().do_GET()

    def do_POST(self):
        if self.path == '/api/seek':
            self.handle_seek_api()
            return
        
        self.send_error(404, "POST endpoint not found")

    def handle_info_api(self):
        try:
            response_data = {
                "playback_time" : self.vp._last_playback_time,
                "duration": self.vp.video_duration
            }
            self.send_json_response(response_data)
        except Exception as e:
            self.send_json_response({"error": str(e)}, status_code=500)

    def handle_seek_api(self):
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            
            post_data = self.rfile.read(content_length)
            
            data = json.loads(post_data.decode('utf-8'))
            
            seek_position = float(data.get('position', 0))
            
            if not 0 <= seek_position <= 100:
                self.send_json_response(
                    {"error": "Seek position must be between 0 and 100"}, 
                    status_code=400
                )
                return
                        
            self.vp.seek(round(seek_position))
            response_data = {
                "success": True, 
                "message": f"Seeked to {seek_position}%",
                "position": seek_position
            }
            self.send_json_response(response_data, status_code=501)

            
        except json.JSONDecodeError:
            self.send_json_response({"error": "Invalid JSON data"}, status_code=400)
        except ValueError:
            self.send_json_response({"error": "Invalid position value"}, status_code=400)
        except Exception as e:
            self.send_json_response({"error": str(e)}, status_code=500)

    def send_json_response(self, data, status_code=200):
        """Helper method to send JSON responses"""
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        
        # Convert data to JSON and encode as bytes
        json_data = json.dumps(data, indent=2)
        self.wfile.write(json_data.encode('utf-8'))

    def end_headers(self):
        # Add CORS headers if needed
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

def start_http_server(output_dir, vp):
    try:
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), output_dir)
    except Exception as e:
        print("Error copying index", e)
    os.chdir(output_dir)

    server_address = ('0.0.0.0', vp.args.port)

    handler = LoggingHTTPRequestHandler
    handler.vp = vp

    httpd = HTTPServer(server_address, handler)  # Use our custom handler
    
    def run_server():
        print(f"Serving HLS stream at http://localhost:{vp.args.port}/")
        print(f"API endpoints: http://localhost:{vp.args.port}/api/status")
        print(f"Make sure you have an index.html file in {output_dir}")
        httpd.serve_forever()

    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    return httpd