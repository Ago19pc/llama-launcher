import sys

args = sys.argv[1:]
if "--voice" in args:
    from .voice_loop import main as voice_main
    sys.exit(voice_main(args))
if any(a in args for a in ("--ptt", "--voice-start", "--voice-stop")):
    from .control import main as control_main
    sys.exit(control_main(args))

from .app import main

main()
