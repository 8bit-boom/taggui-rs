use super::should_request_attention;

#[test]
fn attention_only_when_setting_on_and_window_unfocused() {
    let cases = [
        (true, false, true),
        (true, true, false),
        (false, false, false),
        (false, true, false),
    ];
    for (setting_on, focused, expected) in cases {
        assert_eq!(
            should_request_attention(setting_on, focused),
            expected,
            "setting_on={setting_on} focused={focused}"
        );
    }
}
