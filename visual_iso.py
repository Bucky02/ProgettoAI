"""Isometric demo. Uses the original environment, planners and PPO checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import pygame as pg

from mercury import MercuryEnv
from levels import LEVELS
from color_subgoal import ColorSubgoal
from goal_planner import choose_reachable_goal
from slm_planner import SLMPlanner
from iso_render import (
    WIDTH, HEIGHT, BG, PANEL, CARD, LINE, WHITE, MUTED, CYAN, GOLD, PURPLE,
    GREEN, RED, GOALS, MODES, ACTIONS,
    background, text, wrapped, panel, button, draw_board, mini_map, direction_icon,
)

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "runs/color_ab_originale_200k_seed43/ppo.zip"
COMPARISON = ROOT / "runs/color_ab_local_only_200k_seed43/ppo.zip"
DEMO = ROOT / "runs/all_levels_turns_600k_seed43/ppo.zip"
ORIGINALS = [
    "navigation_train_a", "navigation_train_b", "navigation_dev", "navigation_test",
    "color_train_a", "color_train_b", "color_dev", "color_test", "color_dev_replan",
]
AUXILIARY = [name for name in LEVELS if name not in ORIGINALS]
NAMES = {
    "navigation_train_a": "Navigazione A", "navigation_train_b": "Navigazione B",
    "navigation_dev": "Navigazione · Dev", "navigation_test": "Navigazione · Test",
    "color_train_a": "Cambio colore A", "color_train_b": "Cambio colore B",
    "color_dev": "Cambio colore · Dev", "color_test": "Cambio colore · Test",
    "color_dev_replan": "Barriera e stazioni", "color_train_turn_n": "Inversione nord",
    "color_train_turn_s": "Inversione sud", "color_train_turn_e": "Inversione est",
    "color_train_turn_w": "Inversione ovest",
}
ARROWS = ((pg.K_UP,1),(pg.K_DOWN,2),(pg.K_LEFT,3),(pg.K_RIGHT,4))


class DemoSLM(SLMPlanner):
    def reset(self):
        super().reset()
        self.calls = 0
        self.wait_seconds = 0.0
        self.last_plan = []
        self.last_accepted = False

    def _request_plan(self, state):
        start = perf_counter()
        plan = super()._request_plan(state)
        self.wait_seconds += perf_counter()-start
        self.calls += 1
        self.last_plan = list(plan)
        self.last_accepted = bool(plan)
        return plan


class Session:
    """One episode. Only the worker touches the live simulation."""
    def __init__(self, level, mode, checkpoint, seed):
        self.level = level
        self.mode = mode
        self.checkpoint = checkpoint
        self.seed = seed
        self.simulation = MercuryEnv([level])
        self.planner = None
        self.model = None
        self.env = self.simulation
        if mode == "heuristic":
            self.env = ColorSubgoal(self.simulation, planner=choose_reachable_goal)
        elif mode in ("slm", "slm_replan"):
            self.planner = DemoSLM(replan=mode == "slm_replan")
            self.env = ColorSubgoal(self.simulation, planner=self.planner)

    def reset(self):
        if self.mode != "manual" and self.model is None:
            import torch
            from stable_baselines3 import PPO
            torch.set_num_threads(1)
            self.model = PPO.load(str(self.checkpoint), device="cpu")
            if self.model.observation_space.shape != self.env.observation_space.shape:
                raise ValueError("Il checkpoint non è compatibile con la modalità scelta.")
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.total_return = 0.
        return self.snapshot(0, False, False)

    def step(self, action):
        if self.model is not None:
            prediction,_ = self.model.predict(self.obs, deterministic=True)
            action=int(prediction)
        self.obs,reward,terminated,truncated,self.info=self.env.step(action)
        self.total_return += reward
        return self.snapshot(action, terminated, truncated)

    def snapshot(self, action, terminated, truncated):
        sim=self.simulation
        wrapper=self.env if self.env is not sim else None
        planner=self.planner
        done=terminated or truncated
        goal=getattr(wrapper,"current_goal",None)
        plan=list(getattr(planner,"last_plan",[]))
        if planner is not None:
            source = "Euristica (ripiego)" if getattr(planner,"active_goal",None)!=goal or not planner.last_accepted else "SLM"
        elif wrapper is not None:
            source="Euristica adattiva"
        else:
            source="Controllo diretto"
        return {
            "board":tuple(sim.board), "position":tuple(sim.position),
            "velocity":tuple(sim.velocity), "mass":float(sim.mass),
            "color":int(sim.color), "step":sim.elapsed, "max_steps":sim.max_steps,
            "gate_closed":bool(sim.gate_closed), "has_gate":sim.has_timed_gate,
            "target":tuple(wrapper.current_target) if wrapper is not None and not done else None,
            "waypoint":tuple(wrapper.current_waypoint) if wrapper is not None and not done else None,
            "goal":goal if not done else None, "source":source,
            "action":action, "done":done, "success":bool(self.info.get("is_success")),
            "truncated":truncated, "return":self.total_return,
            "calls":getattr(planner,"calls",0), "wait":getattr(planner,"wait_seconds",0.0),
            "replans":getattr(planner,"replan_count",0),
            "reason":getattr(planner,"last_replan_reason",None), "plan":plan,
        }

    def close(self):
        self.env.close()


class App:
    def __init__(self, args):
        pg.init()
        self.window = pg.display.set_mode((WIDTH, HEIGHT), pg.RESIZABLE)
        pg.display.set_caption("Mercury Lab · Dimostrazione IA")
        self.canvas = pg.Surface((WIDTH,HEIGHT))
        self.clock=pg.time.Clock()
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None
        self.session=None
        self.state=None
        self.previous=None
        self.frame_since=0.0
        self.view="menu"
        self.level=args.level or "color_dev_replan"
        self.mode=args.mode or "slm_replan"
        self.comparison=args.comparison
        self.custom_checkpoint=Path(args.checkpoint).resolve() if args.checkpoint else None
        self.seed=args.seed
        self.hz=args.hz
        self.aux=self.level in AUXILIARY
        self.paused=True
        self.running=True
        self.waiting_since=0.
        self.error=None
        self.back_requested=False
        self.hit={}
        if args.level and args.mode:
            self.open_episode()

    def selected_checkpoint(self):
        if self.mode=="manual":
            return None
        if self.custom_checkpoint:
            return self.custom_checkpoint
        if self.mode=="ppo":
            return BASELINE
        return DEMO
    
    def click_button(self,key,rect,label,mouse,selected=False,enabled=True,size=16):
        result=button(self.canvas,rect,label,mouse,selected,enabled,size)
        if enabled:
            self.hit[key]=result
        return result

    def open_episode(self):
        self.error=None
        checkpoint=self.selected_checkpoint()
        if checkpoint is not None and not checkpoint.is_file():
            self.error=f"Checkpoint non trovato: {checkpoint.name}"
            return
        self.session=Session(self.level,self.mode,checkpoint,self.seed)
        self.view="game"
        self.reset()

    def reset(self):
        self.state=None
        self.previous=None
        self.paused=self.mode!="manual"
        self.frame_since=0.0
        self.waiting_since=perf_counter()
        self.future=self.pool.submit(self.session.reset)
        self.error=None

    def back(self):
        if self.future is not None:
            # Let the active worker finish before touching or closing its environment.
            self.back_requested=True
            return
        if self.session is not None:
            self.session.close()
        self.session=None
        self.state=None
        self.view="menu"
        self.error=None

    def read_future(self):
        if self.future is None or not self.future.done():
            return
        try:
            state=self.future.result()
            self.previous=self.state
            self.state=state
            if self.previous and self.previous["mass"]!=state["mass"]:
                self.previous=None  # respawn must not animate through the void
            self.frame_since=0.
            if state["done"]:
                label="Livello completato" if state["success"] else "Tempo scaduto" if state["truncated"] else "Massa insufficiente"
                print(f"ESITO | {label} | passi={state['step']} | massa={state['mass']:.0%}",flush=True)
        except Exception as error:
            self.error=str(error)
            self.paused=True
        finally:
            self.future=None
        if self.back_requested:
            self.back_requested=False
            self.back()

    def viewport(self):
        w,h=self.window.get_size()
        factor=min(w/WIDTH,h/HEIGHT)
        sw,sh=max(1,round(WIDTH*factor)),max(1,round(HEIGHT*factor))
        return factor,(w-sw)//2,(h-sh)//2,(sw,sh)

    def mouse_position(self,pos):
        f,x,y,_=self.viewport()
        return ((pos[0]-x)/f,(pos[1]-y)/f)

    def change_speed(self,delta):
        options=[2,5,10,20]
        index=min(range(len(options)),key=lambda i:abs(options[i]-self.hz))
        self.hz=options[max(0,min(len(options)-1,index+delta))]

    def handle_hit(self,key):
        if key.startswith("level:"):
            self.level=key.split(":",1)[1]
        elif key.startswith("mode:"):
            self.mode=key.split(":",1)[1]
            self.custom_checkpoint=None
        elif key=="original":
            self.aux=False
            if self.level not in ORIGINALS:
                self.level=ORIGINALS[0]
        elif key=="aux":
            self.aux=True
            if self.level not in AUXILIARY:
                self.level=AUXILIARY[0]
        elif key=="comparison":
            self.comparison=True
            self.custom_checkpoint=None
        elif key=="demo":
            self.comparison=False
            self.custom_checkpoint=None
        elif key=="start":
            self.open_episode()
        elif key=="back":
            self.back()
        elif key=="pause" and self.state and not self.state["done"]:
            self.paused=not self.paused
        elif key=="restart" and self.future is None:
            self.reset()
        elif key=="faster":
            self.change_speed(1)
        elif key=="slower":
            self.change_speed(-1)

    def events(self):
        for event in pg.event.get():
            if event.type==pg.QUIT:
                self.running=False
            elif event.type==pg.MOUSEBUTTONDOWN and event.button==1:
                point=self.mouse_position(event.pos)
                key=next((k for k,r in self.hit.items() if r.collidepoint(point)),None)
                if key:
                    self.handle_hit(key)
            elif event.type==pg.KEYDOWN:
                if self.view=="menu":
                    if event.key==pg.K_RETURN:
                        self.open_episode()
                    elif event.key==pg.K_ESCAPE:
                        self.running=False
                elif event.key==pg.K_ESCAPE:
                    self.back()
                elif event.key==pg.K_r and self.future is None:
                    self.reset()
                elif event.key==pg.K_SPACE and self.state and not self.state["done"]:
                    self.paused=not self.paused
                elif event.key in (pg.K_PLUS,pg.K_EQUALS,pg.K_KP_PLUS):
                    self.change_speed(1)
                elif event.key in (pg.K_MINUS,pg.K_KP_MINUS):
                    self.change_speed(-1)

    def update(self,dt):
        self.read_future()
        if self.view!="game" or self.state is None:
            return
        if self.future is not None:
            return
        if self.paused or self.state["done"] or self.error:
            # Allow an in-flight interpolation to finish even if paused.
            self.frame_since=min(1/self.hz,self.frame_since+dt)
            return
        self.frame_since+=dt
        if self.frame_since<1/self.hz:
            return
        keys=pg.key.get_pressed()
        action=next((a for key,a in ARROWS if keys[key]),0)
        if self.mode=="manual" and self.state["step"]==0 and not action:
            return
        self.waiting_since=perf_counter()
        self.future=self.pool.submit(self.session.step,action)
        # No accumulated game-time while a planner request is pending.

    def header(self):
        text(self.canvas,"MERCURY LAB",(34,22),31,WHITE,True)
        text(self.canvas,"Intelligenza Artificiale · UNISA",(35,60),15,MUTED)
        pg.draw.line(self.canvas,LINE,(34,87),(1246,87),1)

    def menu(self,mouse):
        self.header()
        text(self.canvas,"Scegli un livello",(36,103),24,WHITE,True)
        self.click_button("original",(36,140,170,36),"9 livelli principali",mouse,not self.aux)
        self.click_button("aux",(215,140,192,36),"4 mappe ausiliarie",mouse,self.aux)
        levels=AUXILIARY if self.aux else ORIGINALS
        for i,name in enumerate(levels):
            x=36+(i%3)*286; y=190+(i//3)*159
            r=pg.Rect(x,y,272,145)
            selected=self.level==name
            panel(self.canvas,r,(28,48,66) if selected else PANEL,CYAN if selected else LINE,12)
            self.hit["level:"+name]=r
            role="TRAIN" if "_train_" in name else "TEST" if name.endswith("_test") else "DEV"
            text(self.canvas,str(i+1).zfill(2),(x+13,y+10),14, CYAN if selected else MUTED,True)
            text(self.canvas,role,(x+255,y+10),12,MUTED,False,"topright")
            mini_map(self.canvas,LEVELS[name],(x+14,y+28,245,83))
            text(self.canvas,NAMES.get(name,name),(x+13,y+118),16,WHITE,selected)
        panel(self.canvas,(911,104,335,600))
        text(self.canvas,"Modalità di gioco",(931,124),22,WHITE,True)
        for i,(mode,label) in enumerate(MODES.items()):
            self.click_button("mode:"+mode,(931,167+47*i,295,40),label,mouse,self.mode==mode)
            text(self.canvas,"Modello utilizzato",(931,417),16,MUTED,True)

        if self.mode=="manual":
            detail="Controllo tramite frecce direzionali."
        elif self.mode=="ppo":
            detail="Baseline PPO · seed 43 · 200.704 passi."
        elif self.custom_checkpoint:
            detail=f"Checkpoint personalizzato: {self.custom_checkpoint.name}"
        else:
            detail="Controllore PPO con waypoint, addestrato per 601.088 interazioni."

        wrapped(self.canvas,detail,931,447,295,14,MUTED,max_lines=4)

        if self.mode in ("slm","slm_replan"):
            wrapped(self.canvas,"Ollama locale · Qwen2.5 1.5B. Il ripiego euristico è segnalato a schermo.",931,550,295,14,MUTED)

        self.click_button("start",(931,642,295,45),"Avvia livello",mouse,True)
        if self.error:
            wrapped(self.canvas,self.error,36,680,845,14,RED,max_lines=2)
        text(self.canvas,"Frecce oppure PPO · seleziona livello e modalità",(36,721),15,MUTED)

    def preview_state(self):
        return {"board":LEVELS[self.level],"position":next((x+.5,y+.5)
                for y,row in enumerate(LEVELS[self.level]) for x,v in enumerate(row) if v=="S"),
                "mass":1.0,"color":0,"gate_closed":False}

    def game(self,mouse):
        self.header()
        self.click_button("back",(1108,31,138,38),"Menu / Esc",mouse)
        text(self.canvas,NAMES.get(self.level,self.level),(36,105),26,WHITE,True)
        text(self.canvas,MODES[self.mode],(37,141),17,CYAN)
        panel(self.canvas,(33,175,868,517),fill=(14,24,40))
        state=self.state
        drawn=state or self.preview_state()
        pos=None
        if state and self.previous is not None:
            t=min(1.,self.frame_since*self.hz)
            pos=tuple(a+(b-a)*t for a,b in zip(self.previous["position"],state["position"]))
        # Projection fitted inside the gameplay card; no effect on physics coordinates.
        occupied=[(x,y) for y,row in enumerate(drawn["board"]) for x,tile in enumerate(row) if tile!=" "]
        xs=[(x+a-y-b)*75 for x,y in occupied for a,b in ((0,0),(1,0),(1,1),(0,1))]
        ys=[(x+a+y+b)*40 for x,y in occupied for a,b in ((0,0),(1,0),(1,1),(0,1))]
        left,right=min(xs),max(xs)
        top,bottom=min(ys)-68,max(ys)+30
        scale=min(1.13,800/(right-left),415/(bottom-top))
        origin=(467-(left+right)*scale/2,410-(top+bottom)*scale/2)
        draw_board(self.canvas,drawn,pos,origin=origin,scale=scale)
        # In-board legend stays outside the actual tiles.
        pg.draw.circle(self.canvas,CYAN,(56,660),7,2)
        text(self.canvas,"Waypoint",(69,651),15,MUTED)
        pg.draw.circle(self.canvas,GOLD,(195,660),8,2)
        text(self.canvas,"Bersaglio",(209,651),15,MUTED)
        pg.draw.rect(self.canvas,PURPLE,(331,653,15,15),border_radius=3)
        text(self.canvas,"Varco temporizzato",(354,651),15,MUTED)
        pg.draw.rect(self.canvas,RED,(570,653,15,15),border_radius=3)
        text(self.canvas,"Trappola",(591,651),15,MUTED)

        panel(self.canvas,(917,104,329,588))
        text(self.canvas,"Stato del livello",(937,120),21,WHITE,True)
        if self.error:
            status="Errore"
            color=RED
        elif self.future is not None and (state is None or perf_counter()-self.waiting_since>.12):
            status="Ritorno al menu in attesa" if self.back_requested else "Piano / passo in corso"
            color=PURPLE
        elif state and state["done"]:
            status="Livello completato" if state["success"] else "Tempo scaduto" if state["truncated"] else "Massa insufficiente"
            color=GREEN if state["success"] else RED
        elif self.paused:
            status="In pausa"
            color=GOLD
        else:
            status="In corso"
            color=CYAN
        text(self.canvas,status,(937,151),16,color,True)
        mass=drawn["mass"]
        text(self.canvas,"Massa residua",(937,183),15,MUTED)
        text(self.canvas,f"{mass:.0%}",(1224,181),22,WHITE,True,"topright")
        pg.draw.rect(self.canvas,(38,50,70),(937,211,287,12),border_radius=6)
        if mass:
            pg.draw.rect(self.canvas,GREEN if mass>.5 else GOLD if mass>.25 else RED,
                         (937,211,round(287*mass),12),border_radius=6)
        step=state["step"] if state else 0
        text(self.canvas,"Passi",(937,238),15,MUTED)
        text(self.canvas,f"{step} / 300",(1224,234),21,WHITE,True,"topright")
        pg.draw.line(self.canvas,LINE,(937,268),(1224,268))
        action=state["action"] if state else 0
        direction_icon(self.canvas,(966,307),action)
        text(self.canvas,"Inclinazione del piano",(1006,286),14,MUTED)
        text(self.canvas,ACTIONS[action],(1006,307),21,WHITE,True)
        pg.draw.line(self.canvas,LINE,(937,346),(1224,346))
        text(self.canvas,"Subgoal attivo",(937,363),15,MUTED)
        label=GOALS.get(state["goal"],"—") if state else "—"
        wrapped(self.canvas,label,937,385,290,20,GOLD,True,max_lines=2)
        source=state["source"] if state else "—"
        text(self.canvas,source,(937,435),15,CYAN)
        if state and state["has_gate"]:
            text(self.canvas,"Varco: chiuso" if state["gate_closed"] else "Varco: aperto",
                 (937,460),15,PURPLE)
        if self.mode in ("slm","slm_replan"):
            calls=state["calls"] if state else 0
            wait=state["wait"] if state else 0.
            text(self.canvas,f"Richieste SLM: {calls}  ·  Attesa: {wait:.1f} s",(937,487),15,MUTED)
            if state and state["reason"]:
                wrapped(self.canvas,
                        f"Ripianificazione: {state['reason'].replace('bersaglio station irraggiungibile','stazione principale irraggiungibile')}",
                        937,520,287,16,GOLD,max_lines=3)
            elif state and state["plan"]:
                pretty=" → ".join(GOALS.get(g,g) for g in state["plan"])
                wrapped(self.canvas,pretty,937,520,287,14,MUTED,max_lines=3)
        if self.error:
            wrapped(self.canvas,self.error,937,571,287,14,RED,max_lines=4)
        self.click_button("pause",(937,633,136,40),"Avvia / Pausa",mouse,self.paused,
                          state is not None and not state["done"],14)
        self.click_button("restart",(1080,633,144,40),"Ricomincia",mouse,enabled=self.future is None,size=14)
        if self.future is not None and (state is None or perf_counter()-self.waiting_since>.16):
            step_label="Piano iniziale" if state is None else f"Passo {step+1} in corso"
            panel(self.canvas,(54,190,465,58),fill=(36,29,63),border=PURPLE)
            text(self.canvas,step_label,(70,200),17,WHITE,True)
            text(self.canvas,f"Elaborazione · {perf_counter()-self.waiting_since:.1f} s",(70,224),14,PURPLE)
        if state and state["done"]:
            panel(self.canvas,(239,191,455,76),fill=(22,55,55) if state["success"] else (67,32,45),border=color)
            text(self.canvas,status,(466,212),24,color,True,"center")
            text(self.canvas,f"{step} passi  ·  massa {mass:.0%}  ·  ritorno {state['return']:.2f}",
                 (466,244),16,WHITE,False,"center")
        text(self.canvas,"Spazio pausa · R riavvia · Esc menu",(36,719),15,MUTED)
        self.click_button("slower",(947,705,48,38),"−",mouse)
        text(self.canvas,f"{self.hz:g} passi/s",(1057,724),16,WHITE,False,"center")
        self.click_button("faster",(1120,705,49,38),"+",mouse)

    def run(self):
        try:
            while self.running:
                dt=self.clock.tick(60)/1000
                self.events()
                self.update(dt)
                self.hit={}
                self.canvas.blit(background(),(0,0))
                mouse=self.mouse_position(pg.mouse.get_pos())
                if self.view=="menu":
                    self.menu(mouse)
                else:
                    self.game(mouse)
                _,x,y,size=self.viewport()
                self.window.fill(BG)
                self.window.blit(pg.transform.smoothscale(self.canvas,size),(x,y))
                pg.display.flip()
        finally:
            pg.quit()
            self.pool.shutdown(wait=True)
            if self.session is not None:
                self.session.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level",nargs="?",choices=LEVELS)
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--comparison",action="store_true",help="Usa i checkpoint abbinati del confronto 200k.")
    parser.add_argument("--checkpoint",help="Checkpoint personalizzato.")
    parser.add_argument("--seed",type=int,default=43)
    parser.add_argument("--hz",type=float,default=5)
    args=parser.parse_args()
    if not 1<=args.hz<=20:
        parser.error("--hz deve essere compreso tra 1 e 20.")
    App(args).run()


if __name__=="__main__":
    main()
