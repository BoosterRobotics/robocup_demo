# GameController TeamInfo fields exposed to ROS 2.
# Variable-length arrays accommodate different protocol versions.

uint8 team_number           # unique team number
uint8 field_player_colour   # colour of the team
uint8 goalkeeper_colour     # GameController v20 goalkeeper jersey colour
uint8 goalkeeper            # GameController v20 goalkeeper player number
uint8 score                 # team's score
uint8 penalty_shot          # penalty shot counter
uint16 single_shots         # bits represent penalty shot success
uint16 message_budget       # GameController v20 remaining team-message budget
uint8 coach_sequence        # sequence number of the coach's message
uint8[] coach_message       # the coach's message to the team (length=253)
RobotInfo coach
RobotInfo[] players         # legacy packets carry 11 slots; v20 packets carry 20
