int8 mode
float32 q
float32 dq
float32 ddq
float32 tau_est
# Reported motor temperature.
int8 temperature
# Lost packet count.
uint32 lost
# Motor error flags at index 0, communication frequency at index 1.
uint32[2] reserve
