// Real-time visualizer for the double inverted pendulum on a cart.
//
//   viz_app [--controller N] [--theta1 DEG] [--theta2 DEG]
//           [--frames N --screenshot FILE.png] [--nudges F1,-F2,...]
//           [--capture-every K]
//
// The nonlinear plant runs at 1 kHz (RK4) in real time; the selected controller
// from the suite closes the loop. Keys:
//   LEFT / RIGHT  nudge the cart (force pulse)     SPACE  pause
//   R             reset                            1..5   switch controller
// The side panel (Dear ImGui) changes the controller, force limit, noise,
// plant mass error and cart reference, and shows live plots.
//
// --frames/--screenshot run a fixed number of frames, save a PNG and exit
// (used to check the rendering without a person at the screen). --nudges
// scripts nudges at the given frames (negative = push left), and
// --capture-every K saves every K-th frame as frame_NNNN.png in the working
// directory (tools/make_gif.py turns them into the README GIF).

#include "dip/control/controller_suite.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/rk4.hpp"

#include <imgui.h>
#include <raylib.h>
#include <rlImGui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr int kWidth = 1280;
constexpr int kHeight = 760;
constexpr int kPanelWidth = 430;
constexpr int kSceneWidth = kWidth - kPanelWidth;
constexpr float kPixelsPerMeter = 240.0f;
constexpr float kGroundY = 520.0f;

using Plant = dip::DoubleInvertedPendulum;
using State = Plant::State;
using Input = Plant::Input;

struct Args {
  int controller = 3;  // LQG
  double theta1_deg = 5.0;
  double theta2_deg = -3.0;
  int frames = -1;
  std::vector<int> nudges;  // frame numbers; negative = push left
  int capture_every = 0;
  std::string screenshot;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "-h" || key == "--help") {
      std::puts("usage: viz_app [--controller 0-4] [--theta1 DEG] [--theta2 DEG]\n"
                "               [--frames N --screenshot FILE.png] [--nudges F1,-F2,...]\n"
                "               [--capture-every K]");
      std::exit(0);
    }
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string val = argv[++i];
    if (key == "--controller") a.controller = std::stoi(val);
    else if (key == "--theta1") a.theta1_deg = std::stod(val);
    else if (key == "--theta2") a.theta2_deg = std::stod(val);
    else if (key == "--frames") a.frames = std::stoi(val);
    else if (key == "--screenshot") a.screenshot = val;
    else if (key == "--nudges") {
      size_t pos = 0;
      while (pos < val.size()) {
        const size_t comma = val.find(',', pos);
        a.nudges.push_back(std::stoi(val.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    }
    else if (key == "--capture-every") a.capture_every = std::stoi(val);
    else throw std::invalid_argument("unknown option " + key);
  }
  if (a.controller < 0 || a.controller >= static_cast<int>(dip::kAllControllers.size())) {
    throw std::invalid_argument("--controller must be 0-4");
  }
  return a;
}

/// Fixed-length history for the live plots (oldest sample at `head`).
class History {
 public:
  explicit History(int n) : data_(static_cast<size_t>(n), 0.0f) {}
  void push(double v) {
    data_[head_] = static_cast<float>(v);
    head_ = (head_ + 1) % data_.size();
  }
  void clear() { std::fill(data_.begin(), data_.end(), 0.0f); head_ = 0; }
  void plot(const char* label, const char* overlay, float lo, float hi) const {
    ImGui::PlotLines(label, data_.data(), static_cast<int>(data_.size()), static_cast<int>(head_),
                     overlay, lo, hi, ImVec2(-1.0f, 70.0f));
  }

 private:
  std::vector<float> data_;
  size_t head_ = 0;
};

/// Everything the user can change from the panel.
struct Settings {
  int controller = 3;
  float force_limit = 40.0f;
  float encoder_noise_scale = 1.0f;  // x the default 0.5 mm / 1 mrad
  float force_noise_std = 0.0f;      // random cart force [N]
  float mass_scale = 1.0f;           // plant masses vs the design model
  float x_ref = 0.0f;                // cart target [m] (integral controllers)
  float nudge_force = 15.0f;         // [N]
  float nudge_duration = 0.1f;       // [s]
  float theta1_deg = 5.0f;
  float theta2_deg = -3.0f;
  float speed = 1.0f;
  bool paused = false;
  bool show_estimate = true;
};

class App {
 public:
  explicit App(const Args& args) {
    settings_.controller = args.controller;
    settings_.theta1_deg = static_cast<float>(args.theta1_deg);
    settings_.theta2_deg = static_cast<float>(args.theta2_deg);
    rebuild_controller();
    rebuild_plant();
    reset();
  }

  void reset() {
    s_ = State::Zero();
    s_(1) = settings_.theta1_deg * kDeg;
    s_(2) = settings_.theta2_deg * kDeg;
    t_ = 0.0;
    accumulator_ = 0.0;
    nudge_left_ = 0.0;
    last_force_ = 0.0;
    fallen_ = false;
    cam_x_ = 0.0f;
    ctrl_->reset();
    ctrl_->set_reference(settings_.x_ref);
    for (History* h : {&th1_, &th2_, &x_, &force_}) h->clear();
  }

  void nudge(double direction) {
    nudge_left_ = settings_.nudge_duration;
    nudge_sign_ = direction;
  }

  void frame(float frame_dt) {
    handle_keys();
    if (!settings_.paused && !fallen_) {
      accumulator_ += std::min(frame_dt, 0.05f) * settings_.speed;
      int steps = 0;
      while (accumulator_ >= kDt && steps < 500) {
        step();
        accumulator_ -= kDt;
        ++steps;
        if (fallen_) break;
      }
    }
    cam_x_ += (static_cast<float>(s_(0)) - cam_x_) * std::min(1.0f, 4.0f * frame_dt);

    BeginDrawing();
    ClearBackground(Color{246, 246, 242, 255});
    draw_scene();
    rlImGuiBegin();
    draw_panel();
    rlImGuiEnd();
    EndDrawing();
  }

 private:
  static constexpr double kDt = 1e-3;

  void rebuild_controller() {
    dip::SuiteConfig cfg;
    cfg.force_limit = settings_.force_limit;
    cfg.encoder_sigma *= settings_.encoder_noise_scale;
    if (cfg.encoder_sigma.minCoeff() <= 0.0) cfg.encoder_sigma.setConstant(1e-9);
    ctrl_ = dip::make_controller(dip::kAllControllers[static_cast<size_t>(settings_.controller)], cfg);
    ctrl_->set_reference(settings_.x_ref);
  }

  void rebuild_plant() {
    dip::DipParams p;
    p.cart_mass *= settings_.mass_scale;
    p.m1 *= settings_.mass_scale;
    p.m2 *= settings_.mass_scale;
    plant_ = Plant(p);
  }

  void step() {
    //   u_k = controller(s_k),   s_{k+1} = RK4(s_k, u_k + nudge + w_k, dt)
    const Input u = ctrl_->compute(s_);
    last_force_ = u(0);
    double applied = u(0);
    if (nudge_left_ > 0.0) {
      applied += nudge_sign_ * settings_.nudge_force;
      nudge_left_ -= kDt;
    }
    if (settings_.force_noise_std > 0.0f) applied += settings_.force_noise_std * unit_normal_(rng_);
    s_ = dip::rk4_step(plant_, s_, Input(applied), kDt);
    t_ += kDt;

    if (++log_counter_ % 10 == 0) {
      th1_.push(s_(1) / kDeg);
      th2_.push(s_(2) / kDeg);
      x_.push(s_(0));
      force_.push(last_force_);
    }
    if (!s_.allFinite() || std::abs(s_(1)) > kPi / 2 || std::abs(s_(2)) > kPi / 2) fallen_ = true;
  }

  void handle_keys() {
    if (ImGui::GetIO().WantCaptureKeyboard) return;
    if (IsKeyPressed(KEY_LEFT)) nudge(-1.0);
    if (IsKeyPressed(KEY_RIGHT)) nudge(+1.0);
    if (IsKeyPressed(KEY_SPACE)) settings_.paused = !settings_.paused;
    if (IsKeyPressed(KEY_R)) reset();
    for (int i = 0; i < static_cast<int>(dip::kAllControllers.size()); ++i) {
      if (IsKeyPressed(KEY_ONE + i) && i != settings_.controller) {
        settings_.controller = i;
        rebuild_controller();
      }
    }
  }

  // ------------------------------------------------------------- drawing

  Vector2 to_screen(double x, double y) const {
    return Vector2{static_cast<float>(kSceneWidth / 2.0 + (x - cam_x_) * kPixelsPerMeter),
                   static_cast<float>(kGroundY - y * kPixelsPerMeter)};
  }

  void draw_links(const State& s, Color c1, Color c2, float thick) const {
    const dip::DipParams& p = plant_.params();
    const double x = s(0), cart_top = 0.08;
    const double x1 = x + p.l1 * std::sin(s(1)), y1 = cart_top + p.l1 * std::cos(s(1));
    const double x2 = x1 + p.l2 * std::sin(s(2)), y2 = y1 + p.l2 * std::cos(s(2));
    DrawLineEx(to_screen(x, cart_top), to_screen(x1, y1), thick, c1);
    DrawLineEx(to_screen(x1, y1), to_screen(x2, y2), thick, c2);
    DrawCircleV(to_screen(x, cart_top), thick * 0.8f, DARKGRAY);
    DrawCircleV(to_screen(x1, y1), thick * 0.8f, DARKGRAY);
  }

  void draw_scene() const {
    // Track with a tick every 0.5 m.
    DrawLineEx(Vector2{0, kGroundY}, Vector2{static_cast<float>(kSceneWidth), kGroundY}, 3.0f, GRAY);
    const double left = cam_x_ - kSceneWidth / 2.0 / kPixelsPerMeter;
    for (double m = std::floor(left * 2.0) / 2.0; m < left + kSceneWidth / kPixelsPerMeter; m += 0.5) {
      const Vector2 p = to_screen(m, 0.0);
      DrawLineEx(Vector2{p.x, kGroundY}, Vector2{p.x, kGroundY + 10}, 2.0f, GRAY);
      DrawText(TextFormat("%.1f", m), static_cast<int>(p.x) - 10, static_cast<int>(kGroundY) + 14, 14, GRAY);
    }
    if (std::abs(settings_.x_ref) > 1e-6) {
      const Vector2 r = to_screen(settings_.x_ref, 0.0);
      DrawTriangle(Vector2{r.x, kGroundY + 2}, Vector2{r.x - 8, kGroundY + 16},
                   Vector2{r.x + 8, kGroundY + 16}, DARKGREEN);
    }

    // Cart.
    const Vector2 c = to_screen(s_(0), 0.0);
    DrawRectangleRounded(Rectangle{c.x - 48, c.y - 24, 96, 24}, 0.3f, 6, Color{60, 60, 70, 255});
    DrawCircleV(Vector2{c.x - 30, c.y + 2}, 6, BLACK);
    DrawCircleV(Vector2{c.x + 30, c.y + 2}, 6, BLACK);

    // Estimated configuration (observer) as a ghost, then the true links.
    if (settings_.show_estimate && ctrl_->uses_observer()) {
      draw_links(ctrl_->estimate(), Color{120, 120, 120, 90}, Color{120, 120, 120, 90}, 4.0f);
    }
    draw_links(s_, Color{40, 110, 200, 255}, Color{230, 120, 30, 255}, 9.0f);

    // Control force (blue) and nudge (red) arrows on the cart.
    const float fy = c.y - 12;
    const float fl = static_cast<float>(last_force_) * 3.0f;
    if (std::abs(fl) > 1.0f) {
      DrawLineEx(Vector2{c.x, fy}, Vector2{c.x + fl, fy}, 4.0f, Color{40, 110, 200, 200});
    }
    if (nudge_left_ > 0.0) {
      const float nl = static_cast<float>(nudge_sign_) * 90.0f;
      DrawLineEx(Vector2{c.x - nl, fy - 30}, Vector2{c.x, fy - 30}, 6.0f, RED);
      DrawText("NUDGE", static_cast<int>(c.x - nl / 2) - 24, static_cast<int>(fy) - 54, 16, RED);
    }

    // Status text.
    DrawText(dip::to_string(ctrl_->kind()), 16, 14, 22, DARKGRAY);
    DrawText(TextFormat("t = %6.2f s   F = %+6.1f N   x = %+5.2f m   th1 = %+6.2f deg   th2 = %+6.2f deg",
                        t_, last_force_, s_(0), s_(1) / kDeg, s_(2) / kDeg),
             16, 44, 16, GRAY);
    DrawText("LEFT/RIGHT nudge   SPACE pause   R reset   1-5 controller", 16, kHeight - 30, 16, GRAY);
    if (fallen_) DrawText("FALLEN - press R to reset", kSceneWidth / 2 - 170, 120, 28, RED);
    else if (settings_.paused) DrawText("PAUSED", kSceneWidth / 2 - 50, 120, 28, DARKGRAY);
  }

  void draw_panel() {
    ImGui::SetNextWindowPos(ImVec2(static_cast<float>(kSceneWidth), 0));
    ImGui::SetNextWindowSize(ImVec2(static_cast<float>(kPanelWidth), static_cast<float>(kHeight)));
    ImGui::Begin("Control panel", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);

    ImGui::SeparatorText("Controller");
    const char* names[dip::kAllControllers.size()];
    for (size_t i = 0; i < dip::kAllControllers.size(); ++i) names[i] = dip::to_string(dip::kAllControllers[i]);
    if (ImGui::Combo("##ctrl", &settings_.controller, names, static_cast<int>(dip::kAllControllers.size()))) {
      rebuild_controller();
    }
    bool redesign = ImGui::SliderFloat("force limit [N]", &settings_.force_limit, 5.0f, 200.0f, "%.0f");
    redesign |= ImGui::SliderFloat("encoder noise x", &settings_.encoder_noise_scale, 0.0f, 20.0f, "%.1f");
    if (redesign) rebuild_controller();
    if (ImGui::SliderFloat("cart target [m]", &settings_.x_ref, -1.0f, 1.0f, "%.2f")) {
      ctrl_->set_reference(settings_.x_ref);
    }
    ImGui::TextDisabled("(target is tracked by the integral controllers)");
    ImGui::Checkbox("show estimate (ghost)", &settings_.show_estimate);

    ImGui::SeparatorText("Plant and disturbances");
    if (ImGui::SliderFloat("mass x (vs design)", &settings_.mass_scale, 0.5f, 1.5f, "%.2f")) rebuild_plant();
    ImGui::SliderFloat("random force [N]", &settings_.force_noise_std, 0.0f, 10.0f, "%.1f");
    ImGui::SliderFloat("nudge force [N]", &settings_.nudge_force, 1.0f, 60.0f, "%.0f");
    ImGui::SliderFloat("nudge time [s]", &settings_.nudge_duration, 0.02f, 0.5f, "%.2f");
    if (ImGui::Button("<< nudge")) nudge(-1.0);
    ImGui::SameLine();
    if (ImGui::Button("nudge >>")) nudge(+1.0);

    ImGui::SeparatorText("Simulation");
    ImGui::SliderFloat("start th1 [deg]", &settings_.theta1_deg, -30.0f, 30.0f, "%.1f");
    ImGui::SliderFloat("start th2 [deg]", &settings_.theta2_deg, -30.0f, 30.0f, "%.1f");
    ImGui::SliderFloat("speed", &settings_.speed, 0.1f, 2.0f, "%.1fx");
    if (ImGui::Button("Reset (R)")) reset();
    ImGui::SameLine();
    ImGui::Checkbox("Pause (SPACE)", &settings_.paused);

    ImGui::SeparatorText("Last 20 s");
    char buf[64];
    std::snprintf(buf, sizeof buf, "th1 %+.2f deg", s_(1) / kDeg);
    th1_.plot("##th1", buf, -10.0f, 10.0f);
    std::snprintf(buf, sizeof buf, "th2 %+.2f deg", s_(2) / kDeg);
    th2_.plot("##th2", buf, -10.0f, 10.0f);
    std::snprintf(buf, sizeof buf, "x %+.3f m", s_(0));
    x_.plot("##x", buf, -1.5f, 1.5f);
    std::snprintf(buf, sizeof buf, "F %+.1f N", last_force_);
    force_.plot("##F", buf, -settings_.force_limit, settings_.force_limit);
    ImGui::End();
  }

  Settings settings_;
  Plant plant_;
  std::unique_ptr<dip::Controller> ctrl_;
  State s_ = State::Zero();
  double t_ = 0.0;
  double accumulator_ = 0.0;
  double nudge_left_ = 0.0;
  double nudge_sign_ = 1.0;
  double last_force_ = 0.0;
  bool fallen_ = false;
  float cam_x_ = 0.0f;
  long log_counter_ = 0;
  std::mt19937_64 rng_{99};
  std::normal_distribution<double> unit_normal_{0.0, 1.0};
  History th1_{2000}, th2_{2000}, x_{2000}, force_{2000};
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT);
    InitWindow(kWidth, kHeight, "Double inverted pendulum - real-time control");
    SetTargetFPS(60);
    rlImGuiSetup(false);
    ImGui::GetIO().IniFilename = nullptr;  // fixed layout: do not write imgui.ini
    if (args.frames > 0) ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NoMouse;  // scripted run
    {
      App app(args);
      for (int frame = 0; !WindowShouldClose(); ++frame) {
        for (int n : args.nudges) {
          if (frame == std::abs(n)) app.nudge(n < 0 ? -1.0 : +1.0);
        }
        // Screenshot mode advances the simulation at exactly 60 Hz of sim time.
        app.frame(args.frames > 0 ? 1.0f / 60.0f : GetFrameTime());
        if (args.capture_every > 0 && frame % args.capture_every == 0) {
          TakeScreenshot(TextFormat("frame_%04d.png", frame / args.capture_every));
        }
        if (args.frames > 0 && frame + 1 >= args.frames) {
          if (!args.screenshot.empty()) TakeScreenshot(args.screenshot.c_str());
          break;
        }
      }
    }
    rlImGuiShutdown();
    CloseWindow();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "viz_app: %s\n", e.what());
    return 1;
  }
}
