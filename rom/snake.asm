; Neural-friendly Snake for CHIP-8
; Keys: 2 = up, 8 = down, 4 = left, 6 = right. The playfield wraps at the edges,
; so the only way to die is running into yourself.
;
; Registers
;   V2,V3  head x,y            V4,V5  direction (0, 1 or 255 = -1)
;   V6,V7  food x,y            V8     head index into the body ring buffer
;   V9     tail index          VA     growth still owed (segments)
;   VB     key being checked   VC     timer temp, then "needs new food" flag
;   VD     score (apples)      VE     scratch      V0,V1  load/store scratch
; Body: ring buffer of (x, y) byte pairs at 0x400, indexed by 8-bit counters.

body = 0x400

start:
  cls
  ld v2, 32
  ld v3, 16
  ld v4, 1
  ld v5, 0
  ld v8, 0
  ld v9, 0
  ld va, 3
  ld vd, 0
  call store_head
  ld i, dot
  drw v2, v3, 1
  call place_food

loop:
  ld vc, 3              ; one move every 3 frames (20 moves per second)
  ld dt, vc
wait:
  ld vc, dt
  se vc, 0
  jp wait

  ld vb, 2
  sknp vb
  call go_up
  ld vb, 8
  sknp vb
  call go_down
  ld vb, 4
  sknp vb
  call go_left
  ld vb, 6
  sknp vb
  call go_right

  add v2, v4            ; move the head, wrapping at the edges
  add v3, v5
  ld ve, 63
  and v2, ve
  ld ve, 31
  and v3, ve

  ld vc, 0
  sne v2, v6            ; same column as the food?
  call check_eat

  se va, 0              ; still growing? then keep the tail where it is
  jp grow
  call load_tail        ; otherwise erase the tail and advance it
  ld i, dot
  drw v0, v1, 1
  add v9, 1
  jp move_head
grow:
  add va, 255           ; va -= 1

move_head:
  add v8, 1
  call store_head
  ld i, dot
  drw v2, v3, 1         ; draw the new head; VF = 1 means it hit the body
  se vf, 0
  jp dead
  se vc, 1
  jp loop
  call place_food
  jp loop

check_eat:
  se v3, v7
  ret
eat:
  ld i, dot
  drw v6, v7, 1         ; erase the food pixel before the head lands on it
  add va, 3
  add vd, 1
  ld vc, 1
  ret

place_food:
  rnd v6, 63
  rnd v7, 31
  ld i, dot
  drw v6, v7, 1
  se vf, 1
  ret
  drw v6, v7, 1         ; landed on the snake: undo and try again
  jp place_food

store_head:
  ld i, body
  add i, v8
  add i, v8
  ld v0, v2
  ld v1, v3
  ld [i], v1
  ret

load_tail:
  ld i, body
  add i, v9
  add i, v9
  ld v1, [i]
  ret

go_up:
  se v5, 0
  ret
  ld v4, 0
  ld v5, 255
  ret
go_down:
  se v5, 0
  ret
  ld v4, 0
  ld v5, 1
  ret
go_left:
  se v4, 0
  ret
  ld v4, 255
  ld v5, 0
  ret
go_right:
  se v4, 0
  ret
  ld v4, 1
  ld v5, 0
  ret

dead:
  ld vc, 30             ; pause half a second, then start a new game
  ld dt, vc
dead_wait:
  ld vc, dt
  se vc, 0
  jp dead_wait
  jp start

dot:
  db 0x80
