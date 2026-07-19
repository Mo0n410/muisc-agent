#import <Cocoa/Cocoa.h>

static NSString *const Prefix = @"@@music-agent-gui@@ ";

static NSColor *C(unsigned hex) {
    return [NSColor colorWithCalibratedRed:((hex >> 16) & 255) / 255.0
                                     green:((hex >> 8) & 255) / 255.0
                                      blue:(hex & 255) / 255.0 alpha:1];
}

@interface Meter : NSView
@property CGFloat level;
@property(copy) NSString *state;
@end

@implementation Meter
- (BOOL)isFlipped { return YES; }
- (instancetype)initWithFrame:(NSRect)frame {
    if ((self = [super initWithFrame:frame])) _state = @"idle";
    return self;
}
- (NSColor *)accent {
    if ([_state isEqual:@"listening"]) return C(0x9BE0CB);
    if ([_state isEqual:@"speaking"]) return C(0xE7A882);
    if ([_state isEqual:@"thinking"]) return C(0xA3D2DD);
    if ([_state isEqual:@"error"]) return C(0xE8897A);
    return C(0xD4B26C);
}
- (void)drawRect:(NSRect)rect {
    [C(0x11191B) setFill]; NSRectFill(self.bounds);
    CGPoint p = CGPointMake(NSMidX(self.bounds), 235); CGFloat base = 78;
    NSColor *accent = self.accent;
    for (NSInteger i = 0; i < 40; i++) {
        CGFloat a = M_PI * 2 * i / 40.0 - M_PI / 2;
        CGFloat wave = 0.4 + 0.6 * (sin(i * 2.1 + NSDate.timeIntervalSinceReferenceDate) + 1) / 2;
        CGFloat length = 8 + 35 * _level * wave;
        NSBezierPath *line = [NSBezierPath bezierPath];
        [line moveToPoint:NSMakePoint(p.x + cos(a) * (base + 13), p.y + sin(a) * (base + 13))];
        [line lineToPoint:NSMakePoint(p.x + cos(a) * (base + 13 + length), p.y + sin(a) * (base + 13 + length))];
        line.lineWidth = 3; line.lineCapStyle = NSLineCapStyleRound; [accent setStroke]; [line stroke];
    }
    NSBezierPath *ring = [NSBezierPath bezierPathWithOvalInRect:NSMakeRect(p.x - base, p.y - base, base * 2, base * 2)];
    [C(0x182729) setFill]; [ring fill]; ring.lineWidth = 2; [accent setStroke]; [ring stroke];
    [accent setFill]; [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(p.x - 8, p.y - 18, 16, 20)] fill];
    NSBezierPath *mic = [NSBezierPath bezierPath];
    [mic moveToPoint:NSMakePoint(p.x - 15, p.y)]; [mic curveToPoint:NSMakePoint(p.x + 15, p.y) controlPoint1:NSMakePoint(p.x - 15, p.y + 18) controlPoint2:NSMakePoint(p.x + 15, p.y + 18)];
    [mic moveToPoint:NSMakePoint(p.x, p.y + 12)]; [mic lineToPoint:NSMakePoint(p.x, p.y + 25)];
    mic.lineWidth = 3; mic.lineCapStyle = NSLineCapStyleRound; [accent setStroke]; [mic stroke];
}
@end

@interface Controller : NSObject <NSWindowDelegate>
@property(copy) NSString *root, *python, *user, *session, *buffer;
@property(strong) NSWindow *window;
@property(strong) Meter *meter;
@property(strong) NSTextField *status, *detail;
@property(strong) NSButton *button;
@property(strong) NSPopUpButton *inputMenu, *outputMenu;
@property(strong) NSTask *task;
@property BOOL stopping;
@end

@implementation Controller
- (NSTextField *)label:(NSRect)frame font:(CGFloat)size color:(NSColor *)color bold:(BOOL)bold {
    NSTextField *label = [[NSTextField alloc] initWithFrame:frame];
    label.editable = NO; label.bezeled = NO; label.drawsBackground = NO; label.selectable = NO;
    label.textColor = color; label.font = [NSFont systemFontOfSize:size weight:bold ? NSFontWeightBold : NSFontWeightRegular];
    return label;
}
- (instancetype)initWithRoot:(NSString *)root python:(NSString *)python user:(NSString *)user session:(NSString *)session devices:(NSString *)devicesPath {
    if (!(self = [super init])) return nil;
    _root = root; _python = python; _user = user; _session = session; _buffer = @"";
    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 480, 640) styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable) backing:NSBackingStoreBuffered defer:NO];
    _window.title = @"Music Agent - Voice"; _window.delegate = self;
    _meter = [[Meter alloc] initWithFrame:NSMakeRect(0, 0, 480, 640)]; _window.contentView = _meter;
    NSTextField *sub = [self label:NSMakeRect(30, 28, 360, 18) font:11 color:C(0xA8B2B5) bold:YES]; sub.stringValue = @"MUSIC AGENT"; [_meter addSubview:sub];
    _inputMenu = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(30, 56, 204, 28) pullsDown:NO]; _outputMenu = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(246, 56, 204, 28) pullsDown:NO];
    NSData *deviceData = [NSData dataWithContentsOfFile:devicesPath]; NSDictionary *deviceMap = deviceData ? [NSJSONSerialization JSONObjectWithData:deviceData options:0 error:nil] : @{};
    for (NSArray *pair in @[@[_inputMenu, deviceMap[@"input"] ?: @[], @"麦克风"], @[_outputMenu, deviceMap[@"output"] ?: @[], @"扬声器"]]) {
        NSPopUpButton *menu = pair[0]; [menu addItemWithTitle:pair[2]]; menu.lastItem.representedObject = @(-1);
        for (NSDictionary *entry in pair[1]) { [menu addItemWithTitle:entry[@"name"] ?: @"未知设备"]; menu.lastItem.representedObject = entry[@"id"] ?: @(-1); }
        menu.font = [NSFont systemFontOfSize:11]; [_meter addSubview:menu];
    }
    _status = [self label:NSMakeRect(30, 438, 420, 24) font:15 color:C(0xF2F4F5) bold:YES]; _status.stringValue = @"等待启动"; [_meter addSubview:_status];
    _detail = [self label:NSMakeRect(30, 470, 420, 74) font:14 color:C(0xB5BEC1) bold:NO]; _detail.maximumNumberOfLines = 4; _detail.lineBreakMode = NSLineBreakByWordWrapping; _detail.stringValue = @"识别出的文字会显示在这里。"; [_meter addSubview:_detail];
    _button = [[NSButton alloc] initWithFrame:NSMakeRect(30, 568, 420, 48)]; _button.title = @"启动连续语音"; _button.bezelStyle = NSBezelStyleRounded; _button.bezelColor = C(0x9BE0CB); _button.font = [NSFont systemFontOfSize:13 weight:NSFontWeightBold]; _button.target = self; _button.action = @selector(toggle:); [_meter addSubview:_button];
    [NSTimer scheduledTimerWithTimeInterval:1.0 / 60 target:self selector:@selector(tick:) userInfo:nil repeats:YES];
    return self;
}
- (void)show { [_window center]; [_window makeKeyAndOrderFront:nil]; [NSApp activateIgnoringOtherApps:YES]; }
- (void)tick:(NSTimer *)timer { _meter.level *= 0.84; _meter.needsDisplay = YES; }
- (void)setState:(NSString *)state title:(NSString *)title detail:(NSString *)detail { _meter.state = state; _status.stringValue = title; if (detail.length) _detail.stringValue = detail; _meter.needsDisplay = YES; }
- (void)toggle:(id)sender { _task.running ? [self stop] : [self start]; }
- (void)start {
    NSTask *task = NSTask.new; task.executableURL = [NSURL fileURLWithPath:_python]; task.currentDirectoryURL = [NSURL fileURLWithPath:_root];
    NSMutableArray *arguments = [@[@"-u", @"-m", @"app.voice_cli", @"--continuous", @"--user-id", _user, @"--session-id", _session] mutableCopy];
    NSNumber *selectedInput = (NSNumber *)_inputMenu.selectedItem.representedObject;
    NSNumber *selectedOutput = (NSNumber *)_outputMenu.selectedItem.representedObject;
    if (selectedInput.integerValue >= 0) [arguments addObjectsFromArray:@[@"--device", selectedInput.stringValue]];
    if (selectedOutput.integerValue >= 0) [arguments addObjectsFromArray:@[@"--output-device", selectedOutput.stringValue]];
    task.arguments = arguments;
    NSMutableDictionary *env = NSProcessInfo.processInfo.environment.mutableCopy; env[@"MUSIC_AGENT_GUI_EVENTS"] = @"1"; env[@"PYTHONUNBUFFERED"] = @"1"; task.environment = env;
    NSPipe *input = NSPipe.pipe, *output = NSPipe.pipe; task.standardInput = input; task.standardOutput = output; task.standardError = output;
    __weak Controller *weak = self;
    output.fileHandleForReading.readabilityHandler = ^(NSFileHandle *h) { NSData *d = h.availableData; NSString *s = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding]; if (s.length) dispatch_async(dispatch_get_main_queue(), ^{ [weak receive:s]; }); };
    task.terminationHandler = ^(NSTask *done) { output.fileHandleForReading.readabilityHandler = nil; dispatch_async(dispatch_get_main_queue(), ^{ [weak ended:done]; }); };
    NSError *error; if (![task launchAndReturnError:&error]) { [self setState:@"error" title:@"无法启动" detail:error.localizedDescription]; return; }
    _task = task; _stopping = NO; _button.title = @"结束会话"; [self setState:@"starting" title:@"正在准备" detail:@"加载语音识别与本地音频输出。"];
    [input.fileHandleForWriting writeData:[@"\n" dataUsingEncoding:NSUTF8StringEncoding]];
}
- (void)stop { if (!_task.running) { [self reset]; return; } _stopping = YES; _button.enabled = NO; [self setState:@"stopping" title:@"正在结束" detail:@"正在停止录音并释放音频设备。"] ; [_task interrupt]; }
- (void)receive:(NSString *)text {
    _buffer = [_buffer stringByAppendingString:text]; NSArray *lines = [_buffer componentsSeparatedByString:@"\n"]; _buffer = lines.lastObject;
    for (NSUInteger i = 0; i + 1 < lines.count; i++) { NSString *line = lines[i];
        if ([line hasPrefix:Prefix]) { NSData *d = [[line substringFromIndex:Prefix.length] dataUsingEncoding:NSUTF8StringEncoding]; NSDictionary *e = [NSJSONSerialization JSONObjectWithData:d options:0 error:nil]; NSString *kind = e[@"event"];
            if ([kind isEqual:@"level"]) { _meter.level = MIN(1, pow(MAX(0, [e[@"value"] doubleValue]) / 0.075, 0.48)); }
            else if ([kind isEqual:@"status"]) { NSString *state = e[@"value"] ?: @"idle"; NSDictionary *names = @{@"starting":@"正在准备",@"listening":@"正在聆听",@"thinking":@"正在理解",@"speaking":@"正在播报",@"stopped":@"等待启动"}; [self setState:state title:names[state] ?: @"语音助手" detail:@""]; }
            else if ([kind isEqual:@"transcript"]) { _detail.stringValue = e[@"text"] ?: @""; }
        } else if ([line hasPrefix:@"识别结果："]) _detail.stringValue = line;
        else if ([line hasPrefix:@"助手> "]) _detail.stringValue = [line substringFromIndex:3];
        else if ([line containsString:@"启动失败"] || [line containsString:@"不可用"]) [self setState:@"error" title:@"无法继续" detail:line];
    }
}
- (void)ended:(NSTask *)task { if (_task != task) return; BOOL stopped = _stopping; int code = task.terminationStatus; [self reset]; [self setState:stopped || code == 0 ? @"idle" : @"error" title:stopped || code == 0 ? @"等待启动" : @"已退出" detail:stopped || code == 0 ? @"连续语音已停止。" : [NSString stringWithFormat:@"语音助手以状态码 %d 退出。", code]]; }
- (void)reset { _task = nil; _stopping = NO; _button.title = @"启动连续语音"; _button.enabled = YES; }
- (void)windowWillClose:(NSNotification *)note { [self stop]; [NSApp terminate:nil]; }
@end

@interface Delegate : NSObject <NSApplicationDelegate>
@property(strong) Controller *controller;
@property(copy) NSArray<NSString *> *args;
@end
@implementation Delegate
- (void)applicationDidFinishLaunching:(NSNotification *)note { _controller = [[Controller alloc] initWithRoot:_args[0] python:_args[1] user:_args[2] session:_args[3] devices:_args[4]]; [_controller show]; }
@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSMutableDictionary *v = NSMutableDictionary.new;
        for (int i = 1; i + 1 < argc; i += 2) v[[NSString stringWithUTF8String:argv[i]]] = [NSString stringWithUTF8String:argv[i + 1]];
        if (!v[@"--project-root"] || !v[@"--voice-python"] || !v[@"--user-id"] || !v[@"--session-id"] || !v[@"--devices-file"]) return 1;
        NSApplication *app = NSApplication.sharedApplication; app.activationPolicy = NSApplicationActivationPolicyRegular;
        Delegate *d = Delegate.new; d.args = @[v[@"--project-root"], v[@"--voice-python"], v[@"--user-id"], v[@"--session-id"], v[@"--devices-file"]]; app.delegate = d; [app run];
    } return 0;
}
