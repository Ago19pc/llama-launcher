import sys

if "--voice" in sys.argv[1:]:
    from .voice_loop import main as voice_main
    sys.exit(voice_main(sys.argv[1:]))

from .app import main

main()
