"""Presentation-only recorder. No controller or physics changes."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from experiments.visualization import VideoRecorder
from config import RESULTS_DIR, ensure_results_dirs


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class PresentationRecorder(VideoRecorder):
    def __init__(self, env, fname, scenario):
        super().__init__(env, fname, every=2, size=(720, 480), demo=True)
        self.scenario = scenario
        self.risk = self.push = 0.0
        self.writer = None
        self.last = None
        self.small, self.medium, self.large = font(14), font(20), font(30)
        self.path = None

    def set_telemetry(self, risk, push):
        self.risk, self.push = float(risk), float(push)

    def __call__(self, env, path, step):
        if step % self.every:
            return
        st = env.last_state
        t = float(st.t)
        # Smoothly blend to a side view during two short intervals.
        blend = max(max(0., min(1., (t-a)/1.5, (b-t)/1.5)) for a,b in ((9.,15.),(24.,30.)))
        blend = blend*blend*(3-2*blend)
        side = np.degrees(st.yaw) + 90.
        delta = (side-135.+180.)%360.-180.
        self.cam.azimuth = 135.+blend*delta
        self.cam.elevation = -38.+blend*22.
        self.cam.distance = 4.2-blend*1.5
        super().__call__(env, path, step)
        frame = self.frames.pop()
        canvas = Image.new("RGB", (960, 608), "#101923")
        canvas.paste(Image.fromarray(frame), (0,64))
        d = ImageDraw.Draw(canvas)
        d.text((18,12), "GO1 | AUTONOMOUS TERRAIN NAVIGATION", font=self.medium, fill="white")
        d.text((18,38), "DP / MPC / MRAC / Adaptive residual A2C", font=self.small, fill="#a8bdcc")
        d.text((735,77), "LIVE TELEMETRY", font=self.small, fill="#a8bdcc")
        values = [("Elapsed", f"{t:.2f} s"), ("Forward velocity", f"{st.lin_vel_b[0]:.2f} m/s"),
                  ("Gait frequency", f"{env.controller.gait.params.freq:.2f} Hz"), ("Stability risk", f"{self.risk:.2f} / 1"),
                  ("Body roll / pitch", f"{np.degrees(st.rpy[0]):.1f} / {np.degrees(st.rpy[1]):.1f} deg")]
        for i,(label,value) in enumerate(values):
            y=103+i*58
            d.text((735,y), label, font=self.small, fill="#a8bdcc")
            d.text((735,y+18), value, font=self.medium, fill="white")
        # Label world objects in a fixed top-down course inset, not guessed screen coordinates.
        x0,y0,w,h=730,405,220,126
        terrain=self.scenario.terrain
        def xy(p):
            return (x0+(p[0]+terrain.rx)/(2*terrain.rx)*w, y0+(terrain.ry-p[1])/(2*terrain.ry)*h)
        d.rectangle((x0,y0,x0+w,y0+h), fill="#243440", outline="#607583")
        d.line([xy(p) for p in path], fill="#62d987", width=2)
        for i,ob in enumerate(terrain.obstacles,1):
            d.rectangle((*xy((ob.cx-ob.hx,ob.cy+ob.hy)),*xy((ob.cx+ob.hx,ob.cy-ob.hy))), fill="#d77b68")
            d.text(xy((ob.cx,ob.cy)),str(i),font=self.small,fill="white",anchor="mm")
        for p,label,col in ((self.scenario.start,"START","#64b5ff"),(self.scenario.goal,"GOAL","#ffe066")):
            x,y=xy(p); d.ellipse((x-3,y-3,x+3,y+3),fill=col)
            d.text((x,y-8),label,font=self.small,fill=col,anchor="ms")
        x,y=xy(st.pos); d.ellipse((x-4,y-4,x+4,y+4),fill="white")
        d.text((735,535),"Red: obstacles  |  White: robot",font=self.small,fill="#a8bdcc")
        active = bool(self.push)
        d.rectangle((0,560,960,608),fill="#a13c28" if active else "#203442")
        d.text((18,573),"EXTERNAL PUSH ACTIVE" if active else ("SIDE VIEW | gait detail" if blend>.5 else "TRACKING VIEW | obstacle navigation"),font=self.medium,fill="white")
        self._append(np.asarray(canvas))

    def _append(self, frame):
        if self.writer is None:
            import imageio.v2 as imageio
            ensure_results_dirs()
            self.path = str(RESULTS_DIR / "videos" / self.fname)
            self.writer = imageio.get_writer(self.path, fps=25, codec="libx264", macro_block_size=16)
        self.writer.append_data(frame)
        self.last = frame

    def save(self, fps=25, metrics=None):
        if self.writer is None:
            raise RuntimeError("No presentation frames recorded")
        m=metrics or {}
        canvas=Image.new("RGB",(960,608),"#101923")
        d=ImageDraw.Draw(canvas)
        success=bool(m.get("success"))
        d.text((480,105),"MISSION COMPLETED" if success else "MISSION ENDED",font=self.large,fill="#62d987" if success else "#ffad82",anchor="mm")
        for i,(label,value) in enumerate((("Mission time",f"{m.get('time',0):.2f} s"),("Distance",f"{m.get('distance',0):.2f} m"),("Falls",str(int(m.get('fell',0)))),("Collision flag",str(int(m.get('collision',0)))))):
            y=200+i*65
            d.text((180,y),label,font=self.medium,fill="#a8bdcc")
            d.text((780,y),value,font=self.medium,fill="white",anchor="ra")
        for _ in range(75):
            self.writer.append_data(np.asarray(canvas))
        self.writer.close()
        self.renderer.close()
        return self.path
