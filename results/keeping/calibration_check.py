"""Does mailbox keeping bias the reply calibration fitted on Enron D_G-train?

The engagement reply model (calibration/fit_engagement.py) is fitted on the received mail Enron custodians kept.
Under simulator/society/keeping.py, a D_G-train message (Feb-May 2001) is a year old when the mailboxes were
copied (May 2002): the thirty-day cycle has purged everything left in the inbox, Deleted Items is empty, and what
survives is what its owner filed. Unread mail was never filed, so the kept exposures are read mail, the population
the engine's reply decision applies to (Life._respond_act runs after reading). Answered and unanswered read mail
are filed at nearly the same rate (0.29 vs 0.28), so the kept sample barely tilts the reply rate. Inverse-
probability weighting gives the reply rate among read mail before deletion.

  python results/keeping/calibration_check.py results/keeping/calibration_check.json
"""
import json
import sys
from pathlib import Path

from simulator.society import keeping as KP

prof = json.loads(Path("calibration/profiles/engagement_enron_gtrain.json").read_text())
r_obs = float(prof["reply_rate"])
f_ans = dict(KP.DISPOSITION["answered"])["file"]
f_read = dict(KP.DISPOSITION["read"])["file"]
r_true = (r_obs / f_ans) / (r_obs / f_ans + (1 - r_obs) / f_read)
out = {"what": "reply rate per kept exposure (fitted) vs per read message before deletion (keeping model)",
       "profile": "calibration/profiles/engagement_enron_gtrain.json", "reply_rate_kept": round(r_obs, 5),
       "p_filed_answered": f_ans, "p_filed_read": f_read, "reply_rate_read": round(r_true, 5),
       "relative_change": round(r_true / r_obs - 1, 4),
       "reply_all_and_latency": "unbiased: whether an answered message is filed does not depend on how it was answered"}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
