"""Presentation-only isometric renderer for the Mercury simulator."""
import math
import random
from functools import lru_cache

import pygame as pg
import numpy as np

WIDTH, HEIGHT = 1280, 760
BG = (12, 19, 35)
PANEL = (19, 30, 49)
CARD = (24, 37, 58)
LINE = (48, 67, 94)
WHITE = (232, 242, 250)
MUTED = (153, 174, 197)
CYAN = (87, 220, 241)
GOLD = (255, 205, 100)
PURPLE = (177, 125, 255)
GREEN = (93, 226, 166)
BLUE = (81, 161, 255)
RED = (255, 121, 128)
GOALS = {"station": "Stazione principale", "station_alt": "Stazione alternativa",
         "gate": "Porta colorata", "exit": "Uscita"}
MODES = {"manual": "Manuale", "ppo": "PPO", "heuristic": "PPO + euristica",
         "slm": "PPO + SLM", "slm_replan": "PPO + SLM + replanning"}
ACTIONS = ("Neutro", "Su", "Giù", "Sinistra", "Destra")


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


@lru_cache(maxsize=32)
def font(size, bold=False):
    path = pg.font.match_font("segoeui,dejavusans,arial", bold=bold)
    return pg.font.Font(path, size)


def text(screen, value, pos, size=18, color=WHITE, bold=False, align="topleft"):
    rendered = font(size, bold).render(str(value), True, color)
    rect = rendered.get_rect(**{align: pos})
    screen.blit(rendered, rect)
    return rect


def wrapped(screen, value, x, y, width, size=15, color=MUTED, bold=False, max_lines=4):
    f = font(size, bold)
    lines = []
    line = ""
    for word in str(value).split():
        candidate = (line + " " + word).strip()
        if line and f.size(candidate)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] += "…"
    for i, value in enumerate(lines):
        text(screen, value, (x, y + i * (size + 5)), size, color, bold)
    return y + len(lines) * (size + 5)


def panel(screen, rect, fill=PANEL, border=LINE, radius=15):
    pg.draw.rect(screen, fill, rect, border_radius=radius)
    pg.draw.rect(screen, border, rect, width=1, border_radius=radius)


def button(screen, rect, label, mouse, selected=False, enabled=True, size=16):
    rect = pg.Rect(rect)
    hover = enabled and rect.collidepoint(mouse)
    fill = (38, 74, 90) if selected else CARD
    edge = CYAN if selected else (83, 109, 137) if hover else LINE
    if hover:
        fill = mix(fill, WHITE, .08)
    if not enabled:
        fill, edge = PANEL, LINE
    panel(screen, rect, fill, edge, 9)
    text(screen, label, rect.center, size, WHITE if enabled else MUTED, selected, "center")
    return rect


@lru_cache(maxsize=1)
def background():
    surface = pg.Surface((WIDTH, HEIGHT))
    for y in range(HEIGHT):
        f = y / HEIGHT
        pg.draw.line(surface, mix((17, 29, 51), (8, 14, 27), f), (0, y), (WIDTH, y))
    # Decorative, very faint geometric grid.
    for x in range(0, WIDTH, 48):
        pg.draw.line(surface, (19, 30, 46), (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, 48):
        pg.draw.line(surface, (19, 30, 46), (0, y), (WIDTH, y))
    return surface


def project(x, y, z=0, origin=(392, 186), scale=1):
    return (round(origin[0] + (x-y)*75*scale),
            round(origin[1] + (x+y)*40*scale - z*scale))


def quad(x, y, inset=0, z=0, origin=(392, 186), scale=1):
    return [project(a, b, z, origin, scale) for a,b in (
        (x+inset,y+inset),(x+1-inset,y+inset),
        (x+1-inset,y+1-inset),(x+inset,y+1-inset))]


def prism(screen, x, y, top, height=29, inset=.025, origin=(392,186),
          scale=1, z=0):
    p = quad(x,y,inset,z,origin,scale)
    q = quad(x,y,inset,z-height,origin,scale)
    pg.draw.polygon(screen, mix(top,(5,12,25),.57), [p[1],p[2],q[2],q[1]])
    pg.draw.polygon(screen, mix(top,(7,13,24),.40), [p[2],p[3],q[3],q[2]])
    pg.draw.polygon(screen, top, p)
    pg.draw.lines(screen,mix(top,WHITE,.24),False,[p[3],p[0],p[1]],max(1,round(2*scale)))
    pg.draw.lines(screen,mix(top,BG,.35),False,[p[1],p[2],p[3]],max(1,round(2*scale)))
    return p


def ring(screen, x,y,color, radius=.38,z=3,origin=(392,186),scale=1):
    points=[project(x+radius*math.cos(i*math.tau/48),
                    y+radius*math.sin(i*math.tau/48),z,origin,scale)
            for i in range(48)]
    pg.draw.lines(screen, mix(color,BG,.45), True, points, max(2,round(6*scale)))
    pg.draw.lines(screen, color, True, points, max(1,round(3*scale)))


def floor_tile(screen,x,y,tile,origin,scale):
    rng = random.Random(x*121+y*37)
    base=mix((64,81,107),(91,110,137),rng.random()*.38)
    if tile=="!":
        base=(112,45,58)
    prism(screen,x,y,base,origin=origin,scale=scale)
    for i in range(6):
        inset=.085+i*.018
        pg.draw.polygon(screen,mix(base,WHITE,.055+i*.009),quad(x,y,inset,1,origin,scale))
    pg.draw.lines(screen,mix(base,BG,.3),True,quad(x,y,.09,1,origin,scale),max(1,round(scale)))
    for a,b in ((.12,.12),(.88,.12),(.88,.88),(.12,.88)):
        pg.draw.circle(screen,mix(base,BG,.33),project(x+a,y+b,2,origin,scale),
                       max(1,round(2*scale)))
    # Controlled seams entirely inside the face, no external texture files.
    for _ in range(5):
        a,b=rng.uniform(.15,.8),rng.uniform(.15,.8)
        da,db=rng.uniform(-.10,.10),rng.uniform(-.10,.10)
        pg.draw.line(screen,mix(base,WHITE,.13),project(x+a,y+b,2,origin,scale),
                     project(x+a+da,y+b+db,2,origin,scale),1)
    if tile=="!":
        for i in range(3):
            pg.draw.line(screen,RED,project(x+.18+i*.2,y+.18,2,origin,scale),
                         project(x+.42+i*.2,y+.82,2,origin,scale),max(1,round(3*scale)))
    if tile in "BGE":
        color={"B":BLUE,"G":GREEN,"E":GOLD}[tile]
        prism(screen,x,y,mix(color,BG,.52),height=5,inset=.17,z=5,origin=origin,scale=scale)
        pg.draw.lines(screen,color,True,quad(x,y,.20,6,origin,scale),max(1,round(3*scale)))
        glyph="◆" if tile in "BG" else "⚑"
        text(screen,glyph,project(x+.5,y+.5,8,origin,scale),max(14,round(31*scale)),color,True,"center")
    elif tile=="S":
        pg.draw.lines(screen,CYAN,True,quad(x,y,.28,3,origin,scale),max(1,round(2*scale)))


def upright(screen,x,y,tile,closed,origin,scale):
    if tile=="#":
        prism(screen,x,y,(86,98,126),height=54,inset=.10,z=54,origin=origin,scale=scale)
    elif tile=="X" and closed:
        prism(screen,x,y,(109,70,176),height=68,inset=.13,z=68,origin=origin,scale=scale)
        front=[project(x+.87,y+a,z,origin,scale) for a,z in ((.22,8),(.78,8),(.78,55),(.22,55))]
        pg.draw.polygon(screen,(60,36,112),front)
        pg.draw.lines(screen,PURPLE,True,front,max(1,round(2*scale)))
    elif tile=="X":
        pg.draw.lines(screen,PURPLE,True,quad(x,y,.17,4,origin,scale),max(1,round(3*scale)))
    elif tile in "bg":
        color=BLUE if tile=="b" else GREEN
        # A gate frame with a translucent-looking closed face, all in 2D.
        a=project(x+.52,y+.12,0,origin,scale)
        b=project(x+.52,y+.88,0,origin,scale)
        at=project(x+.52,y+.12,68,origin,scale)
        bt=project(x+.52,y+.88,68,origin,scale)
        if closed:
            pg.draw.polygon(screen,mix(color,BG,.57),[a,b,bt,at])
            pg.draw.lines(screen,mix(color,BG,.12),True,[a,b,bt,at],max(1,round(2*scale)))
        for v,w in ((a,at),(b,bt),(at,bt)):
            pg.draw.line(screen,(33,44,68),v,w,max(3,round(13*scale)))
            pg.draw.line(screen,color,v,w,max(1,round(5*scale)))


@lru_cache(maxsize=24)
def blob_sprite(color, mass_quarters):
    """Generate an original metallic droplet sprite with directional highlights."""
    size=96
    yy,xx=np.mgrid[0:size,0:size].astype(float)
    xx=(xx-(size-1)/2)/(34*(.60+.10*mass_quarters))
    yy=(yy-(size-1)/2)/(26*(.60+.10*mass_quarters))
    angle=np.arctan2(yy,xx)
    shape=1+.055*np.cos(3*angle)+.045*np.sin(5*angle)
    r=np.sqrt(xx*xx+yy*yy)/shape
    z=np.sqrt(np.maximum(0,1-r*r))
    # Contrasting horizontal reflections mimic a polished liquid-metal surface.
    reflection=yy+.17*np.sin(xx*3.4)
    light=.17+.42*z-.18*yy-.12*xx
    band=np.exp(-((reflection+.36)/.13)**2)*.60
    lower=np.exp(-((reflection-.40)/.11)**2)*.45
    dark=np.exp(-((reflection-.06)/.16)**2)*.47
    spec=np.exp(-((xx+.27)**2/.065+(yy+.48)**2/.025))*.80
    rim=np.clip((r-.77)/.18,0,1)*.17
    value=np.clip(light+band+lower+spec+rim-dark,0,1)
    tint=((194,204,221),BLUE,GREEN)[color]
    low=np.array(mix(tint,(6,14,29),.78))
    high=np.array(mix(tint,WHITE,.50))
    rgb=(low+(high-low)*value[...,None]).astype(np.uint8)
    alpha=np.clip((1-r)*13,0,1)*255
    pixels=np.dstack((rgb,alpha.astype(np.uint8)))
    return pg.image.frombuffer(pixels.tobytes(),(size,size),"RGBA").copy()


def draw_board(screen, state, position=None, origin=(392,186), scale=1):
    board=state["board"]
    # Subtle shadows beneath the suspended tiles.
    for y,row in enumerate(board):
        for x,tile in enumerate(row):
            if tile!=" ":
                pg.draw.polygon(screen,(10,17,30),quad(x,y,0,-38,origin,scale))
    cells=sorted(((x,y,tile) for y,row in enumerate(board)
                  for x,tile in enumerate(row) if tile!=" "),key=lambda c:(c[0]+c[1],c[1]))
    for x,y,tile in cells:
        floor_tile(screen,x,y,tile,origin,scale)
    if state.get("target") is not None:
        ring(screen,*state["target"],GOLD,origin=origin,scale=scale)
    if state.get("waypoint") is not None:
        ring(screen,*state["waypoint"],CYAN,radius=.28,z=5,origin=origin,scale=scale)
    pos=state["position"] if position is None else position
    # Depth ordering between the agent and tall objects.
    objects=[(x+y+.8,"tile",(x,y,tile)) for x,y,tile in cells if tile in "#Xbg"]
    objects.append((sum(pos),"blob",None))
    for _,kind,data in sorted(objects,key=lambda z:z[0]):
        if kind=="tile":
            x,y,tile=data
            closed=state["gate_closed"] if tile=="X" else state["color"]!=({"b":1,"g":2}.get(tile))
            upright(screen,x,y,tile,closed,origin,scale)
        else:
            px,py=project(*pos,3,origin,scale)
            sprite=blob_sprite(state["color"],max(0,min(4,round(state["mass"]*4))))
            if scale!=1:
                sprite=pg.transform.smoothscale(sprite,(round(96*scale),round(96*scale)))
            pg.draw.ellipse(screen,(18,24,37),(px-20*scale,py-7*scale,40*scale,14*scale))
            screen.blit(sprite,sprite.get_rect(center=(px,py-round(17*scale))))


def mini_map(screen,board,rect):
    rect=pg.Rect(rect)
    cols=max(map(len,board)); rows=len(board)
    cell=min((rect.width-8)/cols,(rect.height-8)/rows)
    left=rect.centerx-cell*cols/2
    top=rect.centery-cell*rows/2
    colors={"#":(49,58,72),"!":RED,"B":BLUE,"G":GREEN,"b":(48,93,161),
            "g":(48,125,88),"E":GOLD,"X":PURPLE,"S":CYAN}
    for y,row in enumerate(board):
        for x,tile in enumerate(row):
            if tile!=" ":
                p=pg.Rect(round(left+x*cell),round(top+y*cell),max(2,round(cell-2)),max(2,round(cell-2)))
                pg.draw.rect(screen,colors.get(tile,(79,99,126)),p,border_radius=3)


def direction_icon(screen,center,action):
    cx,cy=center
    pg.draw.circle(screen,(33,48,69),center,30)
    if not action:
        pg.draw.circle(screen,CYAN,center,9,2)
        return
    world=((0,0),(0,-1),(0,1),(-1,0),(1,0))[action]
    vector=pg.Vector2(world[0]-world[1], (world[0]+world[1])*.53).normalize()
    tip=pg.Vector2(cx,cy)+vector*21
    base=tip-vector*11
    normal=pg.Vector2(-vector.y,vector.x)*7
    pg.draw.line(screen,CYAN,pg.Vector2(cx,cy)-vector*16,base,4)
    pg.draw.polygon(screen,CYAN,[tip,base+normal,base-normal])
