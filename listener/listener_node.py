"""
ROS2 node for offline speech recognition (ASR).

Responsibility: expose a ROS2 service and coordinate the ASR
pipeline. Contains no audio or recognition logic — delegates
everything to AudioStream, AudioFilter, and SpeechRecognizer.

Service exposed:
    <listener_service>   (listener_interfaces/Listen)

Design patterns applied:
    Facade       (GoF Structural)   — the node hides the ASR pipeline
                                      behind a single service call.
    Strategy     (GoF Behavioral)   — AudioFilter and SpeechRecognizer
                                      are swappable without modifying
                                      this node.
    Factory Method (GoF Creational) — VoskRecognizer.from_parameters()
                                      builds the recognizer; the node
                                      only asks for one.
    Null Object  (GoF Behavioral)   — PassThroughFilter avoids None
                                      checks for the no-filter case.

Principles applied:
    SRP  — this class handles ROS2 communication only.
    DIP  — depends on SpeechRecognizer and AudioStream abstractions,
           not on Vosk or PyAudio directly.

BioRobotics Laboratory, Facultad de Ingenieria, UNAM
"""

import threading

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import (
    MutuallyExclusiveCallbackGroup,
    ReentrantCallbackGroup,
)

from listener_interfaces.srv import Listen
from std_msgs.msg import String

from ament_index_python.packages import get_package_share_directory

from listener.audio_filter import NoiseReduceFilter
from listener.audio_stream import AudioStream
from listener.speech_recognizer import (
    VoskRecognizer,
    load_grammar,
    load_vosk_model,
)


class ListenerNode(Node):
    """
    ROS2 node that exposes the ASR pipeline as a service.

    Responsibility: handle ROS2 communication and delegate
    every audio and recognition task to dedicated components.

    This class contains no Vosk or PyAudio logic.
    """

    def __init__(self) -> None:
        super().__init__("listener_node")

        self._sample_rate = self.declare_parameter("sample_rate", 16000).value
        self._model_path = self.declare_parameter("model_path", "model").value
        self._service_name = self.declare_parameter("listener_service", "listen").value

        self._asr_engine = self.declare_parameter("asr_engine", "whisper").value
        self._whisper_size = self.declare_parameter("whisper_model_size", "small").value
        self._whisper_lang = self.declare_parameter("whisper_language", "en").value
        self._whisper_device = self.declare_parameter("whisper_device", "cuda").value
        self._whisper_compute_type = self.declare_parameter("whisper_compute_type", "int8_float16").value
        self._whisper_cpu_threads = int(self.declare_parameter("whisper_cpu_threads", 6).value)
        self._whisper_beam_size = int(self.declare_parameter("whisper_beam_size", 3).value)
        self._silence_duration_sec = float(
            self.declare_parameter("silence_duration_sec", 1.1).value
        )

        self._gui_callback_group = MutuallyExclusiveCallbackGroup()
        # Reentrant: a new Listen request must be able to arrive while an
        # older one is still blocked waiting for speech, so it can supersede
        # it (see _handle_listen). Audio access is serialised by _audio_lock.
        self._asr_callback_group = ReentrantCallbackGroup()

        # "Latest request wins": clients time out and re-send Listen requests.
        # Without this, abandoned requests queue up in the node and every
        # recognised utterance is answered to a client that already gave up.
        self._request_lock = threading.Lock()
        self._latest_request_id = 0
        self._audio_lock = threading.Lock()

        self._package_share_dir = self._resolve_package_share()
        self._model = self._load_model()
        self._vad = self._load_vad()
        self._audio_stream = None

        self._gui_state_pub = self.create_publisher(
            String, "/hsrb/gui/state", 10, callback_group=self._gui_callback_group
        )
        self._srv = self.create_service(
            Listen,
            self._service_name,
            self._handle_listen,
            callback_group=self._asr_callback_group,
        )
        self.get_logger().info(f"ASR service ready: /{self._service_name}")

    # ──────────────────────────────────────────────────────────────────────────
    # Initialization helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _resolve_package_share(self) -> str:
        """Resolve the ROS2 package share directory path."""
        try:
            return get_package_share_directory("listener")
        except Exception as exc:
            self.get_logger().error(f"Could not resolve package share: {exc}")
            rclpy.shutdown()
            raise

    def _load_model(self):
        """Load the selected ASR model; shut down if not found"""
        if self._asr_engine == "whisper":
            from listener.whisper_model_loader import load_whisper_model

            model = load_whisper_model(
                model_size=self._whisper_size,
                device=self._whisper_device,
                compute_type=self._whisper_compute_type,
                cpu_threads=self._whisper_cpu_threads,
                logger=self.get_logger(),
            )
        else:
            model = load_vosk_model(
                self._package_share_dir, self._model_path, self.get_logger()
            )

        if model is None:
            self.get_logger().error("ASR model could not be loaded. Shutting down.")
            rclpy.shutdown()
            raise RuntimeError("ASR model not found.")
        return model

    def _load_vad(self):
        """
        Load the Silero VAD once at startup (Whisper engine only).

        Loading it per request added latency and made torch.hub query
        GitHub on every Listen call.
        """
        if self._asr_engine != "whisper":
            return None
        from listener.vad import SileroVAD

        return SileroVAD.from_parameters(self._sample_rate, self.get_logger())

    def _publish_gui_state(self, state: str):
        msg = String()
        msg.data = state
        self._gui_state_pub.publish(msg)

    def _build_audio_stream(self) -> AudioStream:
        """Compose AudioStream with the noise-reduction filter."""
        audio_filter = NoiseReduceFilter(self._sample_rate)
        return AudioStream(
            sample_rate=self._sample_rate,
            audio_filter=audio_filter,
        )

    def _ensure_audio_stream(self) -> AudioStream:
        """Lazily open AudioStream on demand (call under _audio_lock)."""
        if self._audio_stream is None:
            self._audio_stream = self._build_audio_stream()
        return self._audio_stream

    def _reset_audio_stream(self) -> None:
        """Safely close and clear AudioStream so next request re-initializes PortAudio (call under _audio_lock)."""
        if self._audio_stream is not None:
            try:
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None

    # ──────────────────────────────────────────────────────────────────────────
    # Service callback
    # ──────────────────────────────────────────────────────────────────────────

    def _handle_listen(self, request, response):
        """
        Service callback for the Listen service.

        Restarts the audio stream on every call to flush stale
        buffers, then recognises one utterance.

        Only the most recent request is served: when a new request
        arrives, any older request still waiting for speech is aborted
        (success=False) because its client has already timed out.
        """
        if not request.enable:
            with self._request_lock:
                self._latest_request_id += 1
            self.get_logger().info("Listener disabled by request.")
            with self._audio_lock:
                self._publish_gui_state("idle")
            response.success = True
            response.recognized_speech = ""
            return response

        with self._request_lock:
            self._latest_request_id += 1
            request_id = self._latest_request_id

        def superseded() -> bool:
            return request_id != self._latest_request_id

        response.success = False
        response.recognized_speech = ""

        grammar_rules = self._load_grammar_if_requested(request.grammar)
        recognizer = self._build_recognizer(grammar_rules)

        # Wait for any older request to notice it was superseded and release
        # the microphone (it checks once per audio frame).
        with self._audio_lock:
            if superseded() or not rclpy.ok():
                self.get_logger().info(
                    f"Listen request #{request_id} superseded before starting."
                )
                return response

            self._publish_gui_state("micro")
            text = ""
            try:
                audio_stream = self._ensure_audio_stream()
                audio_stream.restart()
                text = recognizer.recognize(
                    audio_stream, should_stop=superseded
                )
            except OSError as exc:
                self.get_logger().error(
                    f"Audio stream error during listen #{request_id}: {exc}; resetting audio stream."
                )
                self._reset_audio_stream()
                return response
            finally:
                if self._audio_stream is not None:
                    self._audio_stream.stop()
                if not superseded():
                    self._publish_gui_state("idle")

        if superseded():
            self.get_logger().info(
                f"Listen request #{request_id} superseded by a newer request; "
                f"discarding result {text!r}."
            )
            return response

        response.recognized_speech = text
        response.success = True
        return response

    def _load_grammar_if_requested(self, grammar_filename: str):
        """Load grammar rules only when a filename was provided."""
        if not grammar_filename:
            return None
        return load_grammar(
            self._package_share_dir, grammar_filename, self.get_logger()
        )

    def _build_recognizer(self, grammar_rules):
        """FActory dispatch: return the right SpeechRecognizer implementation."""
        if self._asr_engine == "whisper":
            from listener.whisper_recognizer import WhisperRecognizer

            return WhisperRecognizer.from_parameters(
                model=self._model,
                sample_rate=self._sample_rate,
                language=self._whisper_lang,
                vad=self._vad,
                beam_size=self._whisper_beam_size,
                silence_duration_sec=self._silence_duration_sec,
                logger=self.get_logger(),
            )

        return VoskRecognizer.from_parameters(
            model=self._model,
            sample_rate=self._sample_rate,
            grammar_rules=grammar_rules,
            logger=self.get_logger(),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Shutdown
    # ──────────────────────────────────────────────────────────────────────────

    def destroy_node(self) -> None:
        """Release audio resources before destroying the node."""
        self.get_logger().info("Closing audio stream...")
        if self._audio_stream is not None:
            self._audio_stream.close()
            self._audio_stream = None
        super().destroy_node()


# ============================================================
# Entry point
# ============================================================


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ListenerNode()
    # Multi-threaded so a new Listen request can be received (and supersede
    # the previous one) while an older request is still blocked on audio.
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
