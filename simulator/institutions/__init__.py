"""Institutional processes (engine v11, docs/process_spec.md).

Institutions differ in what they do: their staffing, the processes they run, and the medium each process step
uses. Every process is reusable and configured per institution type (configs/<archetype>.yaml). The actor and
communication machinery is shared with every other part of the engine: process acts go through both
executors' send() and the existing channels, so authorization, writer, reader, inbox triage and acquisition
apply unchanged.

  participation.py  obligation and attendance model shared by every institution
  meetings.py       meeting series: invitation, agenda, attendance, regrets, delegation, cancellation, holding,
                    report-back, minutes, action items
  engine.py         configuration, positions, membership, media, installation, process log
"""
