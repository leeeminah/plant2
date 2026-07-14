"""
carla_pygame_viewer.py
CARLA 차량 추종 pygame 카메라 뷰어 (독립 클래스)

사용법:
    viewer = CarlaPygameViewer(vehicle)
    # 메인 루프 안에서:
    if not viewer.render():
        break  # ESC 또는 창 닫기
    # 다른 차량으로 전환:
    viewer.switch_target(other_vehicle)
    # 종료 시:
    viewer.destroy()
"""

import carla
import pygame
import numpy as np
import weakref
import threading


class CarlaPygameViewer:
    CAMERA_PRESETS = [
        # (위치 오프셋 배율, pitch, 이름)
        ('3인칭 후방', (-2.0, 0.0, 2.0), 8.0, carla.AttachmentType.SpringArmGhost),
        ('1인칭',     ( 0.8, 0.0, 1.3), 0.0, carla.AttachmentType.Rigid),
        ('3인칭 상단', (-2.8, 0.0, 4.6), 6.0, carla.AttachmentType.SpringArmGhost),
        ('측면',      (-1.0,-1.0, 0.4), 0.0, carla.AttachmentType.Rigid),
    ]

    def __init__(self, vehicle, width=1280, height=720):
        self._width = width
        self._height = height
        self._surface = None
        self._lock = threading.Lock()
        self._camera = None
        self._cam_index = 0
        self._vehicle = vehicle
        self._alive = True

        pygame.init()
        pygame.font.init()
        self._font = pygame.font.SysFont('mono', 16)
        self._display = pygame.display.set_mode(
            (width, height),
            pygame.HWSURFACE | pygame.DOUBLEBUF
        )
        pygame.display.set_caption('CARLA Viewer  [TAB: 카메라 전환 | ESC: 종료]')

        self._attach_camera(vehicle)

    # ------------------------------------------------------------------
    def _attach_camera(self, vehicle):
        if self._camera is not None:
            self._camera.stop()
            self._camera.destroy()
            self._camera = None
        with self._lock:
            self._surface = None

        world = vehicle.get_world()
        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self._width))
        bp.set_attribute('image_size_y', str(self._height))
        bp.set_attribute('fov', '90')

        name, (bx, by, bz), pitch, attach_type = self.CAMERA_PRESETS[self._cam_index]
        ext = vehicle.bounding_box.extent
        transform = carla.Transform(
            carla.Location(
                x=bx * (0.5 + ext.x),
                y=by * (0.5 + ext.y),
                z=bz * (0.5 + ext.z),
            ),
            carla.Rotation(pitch=pitch)
        )

        self._camera = world.spawn_actor(bp, transform,
                                         attach_to=vehicle,
                                         attachment_type=attach_type)
        weak_self = weakref.ref(self)
        self._camera.listen(lambda img: CarlaPygameViewer._on_image(weak_self, img))
        self._vehicle = vehicle
        pygame.display.set_caption(
            f'CARLA Viewer | {vehicle.type_id} | {name}  [TAB: 카메라 | ESC: 종료]'
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _on_image(weak_self, image):
        self = weak_self()
        if not self:
            return
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3][:, :, ::-1]
        surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
        with self._lock:
            self._surface = surface

    # ------------------------------------------------------------------
    def switch_target(self, vehicle):
        """다른 차량으로 카메라 대상 전환"""
        self._attach_camera(vehicle)

    def next_camera(self):
        """카메라 프리셋 순환 (TAB)"""
        self._cam_index = (self._cam_index + 1) % len(self.CAMERA_PRESETS)
        self._attach_camera(self._vehicle)

    # ------------------------------------------------------------------
    def render(self):
        """
        pygame 이벤트 처리 + 화면 갱신.
        Returns False → 종료 요청(ESC / 창 닫기), True → 계속
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_TAB:
                    self.next_camera()

        self._display.fill((0, 0, 0))
        with self._lock:
            if self._surface is not None:
                self._display.blit(self._surface, (0, 0))

        self._render_hud()
        pygame.display.flip()
        return True

    def _render_hud(self):
        try:
            v = self._vehicle.get_velocity()
            speed = (v.x**2 + v.y**2 + v.z**2) ** 0.5 * 3.6
            loc = self._vehicle.get_location()
            cam_name = self.CAMERA_PRESETS[self._cam_index][0]
            lines = [
                f'Vehicle : {self._vehicle.type_id}',
                f'Speed   : {speed:5.1f} km/h',
                f'Pos     : ({loc.x:.1f}, {loc.y:.1f}, {loc.z:.1f})',
                f'Camera  : {cam_name}  [TAB: 전환]',
            ]
            bg = pygame.Surface((260, len(lines) * 20 + 10))
            bg.set_alpha(130)
            bg.fill((0, 0, 0))
            self._display.blit(bg, (8, 8))
            for i, line in enumerate(lines):
                surf = self._font.render(line, True, (255, 255, 255))
                self._display.blit(surf, (12, 12 + i * 20))
        except Exception:
            pass

    # ------------------------------------------------------------------
    def destroy(self):
        if self._camera is not None:
            self._camera.stop()
            self._camera.destroy()
            self._camera = None
        pygame.quit()
