"""2B Lattice-Boltzmann (D2Q9) sanal rüzgar tüneli - saf NumPy."""

import cv2
import numpy as np

import config

CX = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
CY = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1])
W = np.array(
    [4 / 9, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36], dtype=np.float32
)
OPP = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])


def place_car(mask, nx=config.TUNNEL_NX, ny=config.TUNNEL_NY):
    """Maskeyi kırpıp tünel ızgarasına, zemine oturacak şekilde yerleştirir."""
    car = np.zeros((ny, nx), bool)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return car
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    s = min(config.CAR_HEIGHT_RATIO * ny / h, config.CAR_WIDTH_RATIO * nx / w)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    x0 = int(config.CAR_X_RATIO * nx)
    y1 = ny - config.GROUND_ROWS
    car[y1 - nh : y1, x0 : x0 + nw] = crop
    return car


class WindTunnel:
    def __init__(self, car, u_in=config.WIND_SPEED, tau=config.TAU):
        self.ny, self.nx = car.shape
        self.car = car
        self.obst = car.copy()
        self.obst[-config.GROUND_ROWS :, :] = True
        self.u_in, self.tau = u_in, tau

        fluid = ~self.obst
        # aracın içine akışkandan gelen bağlantılar (kuvvet hesabı)
        self.in_links = np.stack(
            [car & np.roll(fluid, (CY[i], CX[i]), axis=(0, 1)) for i in range(9)]
        )
        ys, xs = np.nonzero(car)
        self.car_x0 = int(xs.min()) if len(xs) else 0
        self.car_x1 = int(xs.max()) if len(xs) else self.nx // 3
        self.car_y0 = int(ys.min()) if len(ys) else 0
        self.car_h = int(ys.max() - ys.min() + 1) if len(ys) else 1
        self.reset()

    def reset(self):
        rho = np.ones((self.ny, self.nx), np.float32)
        ux = np.full((self.ny, self.nx), self.u_in, np.float32)
        ux[self.obst] = 0
        uy = np.zeros_like(ux)
        self.F = self.equilibrium(rho, ux, uy)
        self.rho, self.ux, self.uy = rho, ux, uy
        self.fx = 0.0

    @staticmethod
    def equilibrium(rho, ux, uy):
        cu = CX.astype(np.float32)[:, None, None] * ux + CY.astype(np.float32)[:, None, None] * uy
        usq = ux**2 + uy**2
        return (W[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * usq)).astype(
            np.float32
        )

    def step(self, n=1):
        for _ in range(n):
            F = self.F
            top = F[[5, 4, 6], 0].copy()
            for i in range(9):  # akış (streaming)
                F[i] = np.roll(F[i], (CY[i], CX[i]), axis=(0, 1))

            # Üstte yansıtma, altta sabit zemin. Sarılan kenarları değiştir.
            F[[1, 2, 8], 0] = top
            F[:, -1] = W[:, None]
            F[:, :, -1] = F[:, :, -2]
            u = self.u_in
            F[:, :, 0] = (W * (1 + 3 * CX * u + 4.5 * (CX * u) ** 2 - 1.5 * u * u))[:, None]
            # momentum değişimi ile araca etkiyen yatay kuvvet
            self.fx = float(
                sum(2.0 * CX[i] * F[i][self.in_links[i]].sum() for i in range(9) if CX[i])
            )

            bnd = F[:, self.obst][OPP]  # sıçrama (bounce-back)
            rho = F.sum(axis=0)
            ux = (F * CX.astype(np.float32)[:, None, None]).sum(axis=0) / rho
            uy = (F * CY.astype(np.float32)[:, None, None]).sum(axis=0) / rho
            ux[:, 0], uy[:, 0], rho[:, 0] = self.u_in, 0.0, 1.0  # giriş
            F += -(F - self.equilibrium(rho, ux, uy)) / self.tau  # çarpışma
            F[:, self.obst] = bnd
            ux[self.obst] = 0
            uy[self.obst] = 0
            self.rho, self.ux, self.uy = rho, ux, uy
        if not np.isfinite(self.rho).all() or self.rho.min() <= 0:
            raise FloatingPointError("Simulasyon kararsiz: WIND_SPEED'i dusur veya TAU'yu artir.")

    # ---------- ölçümler ----------
    def speed(self):
        return np.hypot(self.ux, self.uy)

    def vorticity(self):
        # Görüntüde y aşağı doğru artar.
        return np.gradient(self.uy, axis=1) - np.gradient(self.ux, axis=0)

    def drag_coefficient(self):
        return float(self.fx / (0.5 * self.u_in**2 * self.car_h))


def render(tunnel, mode="hiz", scale=config.DISPLAY_SCALE):
    if mode == "girdap":
        v = np.clip(tunnel.vorticity() / (0.25 * tunnel.u_in), -1, 1)
        img = cv2.applyColorMap(((v + 1) * 127.5).astype(np.uint8), cv2.COLORMAP_JET)
    else:
        s = np.clip(tunnel.speed() / (2 * tunnel.u_in), 0, 1)
        cm = cv2.COLORMAP_TURBO
        img = cv2.applyColorMap((s * 255).astype(np.uint8), cm)
    img[tunnel.obst] = (40, 40, 40)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
