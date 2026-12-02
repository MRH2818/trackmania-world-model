// TMInterface 2.1.4 AngelScript plugin for controllable-physics world model data collection.
//
// Install:
//   Copy this file to: %USERPROFILE%\Documents\TMInterface\Plugins\Physics_Mod.as
//   (alongside Linesight's Python_Link.as)
//
// How it works:
//   Registers two TMInterface console variables controlled from Python via C_EXECUTE_COMMAND:
//     - set wm_gravity_scale <float>   (1.0 = normal TMNF gravity; 0.4 = moon; 2.0 = heavy)
//     - set wm_speed_scale   <float>   (1.0 = normal speed/drag; <1.0 = drag; >1.0 = boost)
//   Every 10 ms physics tick, applies the corresponding velocity deltas to
//   simManager.Dyna.CurrentState.LinearSpeed.

void Main() {
    RegisterVariable("wm_gravity_scale", 1.0);
    RegisterVariable("wm_speed_scale", 1.0);
}

void OnRunStep(SimulationManager@ simManager) {
    if (simManager.RaceTime < 0) {
        return;
    }

    double gScale = GetVariableDouble("wm_gravity_scale");
    double vScale = GetVariableDouble("wm_speed_scale");

    // Fast path: 100% untouched native TMNF physics when nominal
    if (Math::Abs(gScale - 1.0) < 0.001 && Math::Abs(vScale - 1.0) < 0.001) {
        return;
    }

    vec3 vel = simManager.Dyna.CurrentState.LinearSpeed;
    const float dt = 0.01f; // TMNF runs at fixed 100 Hz (10 ms/tick)

    // 1. Custom gravity: native TMNF applies ~-9.81 m/s^2 along Y.
    //    Adding (1.0 - gScale) * 9.81 * dt cancels or amplifies gravity smoothly.
    if (Math::Abs(gScale - 1.0) >= 0.001) {
        vel.y += float((1.0 - gScale) * 9.81) * dt;
    }

    // 2. Speed / drag scaling along horizontal motion (XZ plane)
    if (Math::Abs(vScale - 1.0) >= 0.001) {
        float horizSpeed = Math::Sqrt(vel.x * vel.x + vel.z * vel.z);
        if (horizSpeed > 0.5f) {
            // Smooth per-tick exponential drag (<1.0) or thrust (>1.0), capped for stability
            float factor = 1.0f + float(vScale - 1.0) * 0.015f;
            float nextHoriz = horizSpeed * factor;
            if (nextHoriz < 250.0f) {
                vel.x *= factor;
                vel.z *= factor;
            }
        }
    }

    simManager.Dyna.CurrentState.LinearSpeed = vel;
}

PluginInfo@ GetPluginInfo() {
    auto info = PluginInfo();
    info.Name = "WorldModel Physics Mod";
    info.Author = "trackmania_word_model";
    info.Version = "1.0.0";
    info.Description = "Applies wm_gravity_scale and wm_speed_scale per 10ms physics tick.";
    return info;
}
