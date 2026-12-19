# Browser frame analysis — notes (19/12)

Method (in YouTube tab "seed", built-in browser on Noam's PC):
- startCap(a,b,rate=2,step=0.25): plays video at 2x, 1080p, grabs near-half crop (src 4K coords x700-3200,y600-1550 -> 1250x475 JPEG) every 0.25s media via setInterval+createImageBitmap (rAF/rVFC are throttled to 1Hz in the pane; setInterval is not). Stores CAP.frames [{t,m,blob}], m = motion in net strip.
- rallies(a,b): rally segments from m (>=12.5, gap<=3s, len>=4s).
- view(times,cols,crop): draws tiles on overlay canvas OV; must screenshot TWICE (first is stale paint) or wait 1.5s.
- keyf(a,b,n): n top-motion frames in a rally, spaced >=0.75s.
- 2 cols x 3-4 rows of crop [150,30,950,330] = jersey numbers readable.
- Pink-shoe detection tried: too noisy at this resolution. Abandoned.

Findings set 1 (video starts mid set 1; set 1 ends ~21:30, break 21:40-22:20, set 2 from ~22:40 with RA far side):
- RA players seen: 4 (libero, white), 7 STEIN, 8 LIMON, 10 DRORI (other middle), 11 GELBART, 16 SELA, 5 (Noam).
- 0:21-5:23 rallies: libero on court, #10 front row -> Noam back row (off court).
- 5:50 rally (352-365): #10 serving, Noam front row at net. Netanya attack 5:53.6, RA block; huddle 5:57.7.
- 14:40, 16:40-16:50: Noam at net middle. 16:10 timeout. 16:41 Netanya celebrating a point.
- Noam (#5) front-row stretch in set 1: ~12:47-14:14 (rallies 797-803, 814-818, 827-832, 837-850, 854-860), maybe serve ~14:56.
  13:22 at net center ready; 13:34-13:36 at net center then slides right, Netanya attacks from our left, #5 NOT in the block (late/stayed middle); 13:37 #11 dig.
  13:50-13:52 #5 transition off net after our attack; 14:05.4 double block center-left (#7 + another, unclear if #5).
  Camera sometimes cuts to a close-up of #10 DRORI (uploader's player).
- 4K zoom verdicts set 1 (sheet4k):
  12:58.3-12:59.2: Netanya attacks our right (pos 2), #7 single block; #5 was on left side (just jumped there) -> no double block. Neutral/late.
  13:36: attack from our left; #5 stayed middle -> no double block. Late read (bad).
  14:05.0: double block center with #7, #5 arms up; ball rebounds into our court playable -> block touch (good).
  14:58.9-14:59.4: double block with #8 left-center, closed on time; touch, ball stays in play; RA won rally 15:06 (good).
  5:50-5:57 rally: #5 front row, RA huddle after -> RA point.
  #5 still on court 15:28-15:33.
  Subs seen later in set 1: #3 (serves), #13, #24.
- Set 1 rallies 850+: [854,860],[897,914],[924,933],[997,1009],[1048,1058],[1077,1081],[1138,1157],[1161,1166],[1183,1188],[1195,1201],[1209,1239]
- Set 3 capture started 3030-4800 (frames of set 1 freed).
## Set 3 (break 50:30-51:30, first rally 53:58, ends ~76:40; RA near side)
- Unattended capture broke (timers throttled when nobody watches the pane) -> re-captured while polling.
- #5 front row: ~58:30-62:20 and ~70:55-72:40; back row/off 54-58, 63-70. Subs: #34 (from ~72), #24, #3.
- 58:50.2: DOUBLE BLOCK #5+#7 on our right -> ball back to their side -> team celebrates = block point (good, likely stuff).
- 59:15.6: double block our left, ball deflected high back into our court, dug at right -> block touch (good; #5 likely one of the blockers).
- 60:16.2-60:16.6: double block left-center, #5 + #8 land together -> closed the left side this time (good).
- 60:40.5: RA attack at right, team huddle with #5 -> RA point.
- 62:18-62:21: #5 at net center, ball lands in our back court -> Netanya point (no block visible).
- 63:04.7: double block left-center, #8 fist pump after -> RA point (blockers not identified).
- 71:04: on our attack #5 stands ~3m off the net while libero bump-sets -> no quick option (improve: be ready for quick even on bad pass).
- 71:40.0: double block #34+#5 left-center, ball goes past outside the block, libero digs (ok).
- 72:13: ball at net center, #5 nearby; unclear.

- rally list 0-755: [23,33],[77,89],[103,108],[129,139],[156,161],[176,184],[203,227],[237,258],[266,280],[289,304],[325,340],[352,365],[376,387],[392,413],[425,432],[472,493],[512,530],[539,549],[553,558],[576,582],[588,594],[619,652],[690,699],[713,723],[741,754]
