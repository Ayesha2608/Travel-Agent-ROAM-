import trip_planner as tp


def test_dotenv_key_is_loaded_without_mutating_environment(tmp_path, monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.setattr(tp, '__file__', str(tmp_path / 'trip_planner.py'))
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('GROQ_API_KEY="test-local-key"\n', encoding='utf-8')
    assert tp.get_setting('GROQ_API_KEY') == 'test-local-key'
    assert 'GROQ_API_KEY' not in tp.os.environ


def test_environment_takes_priority_over_dotenv(tmp_path, monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-environment-key')
    monkeypatch.setattr(tp, '__file__', str(tmp_path / 'trip_planner.py'))
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('GROQ_API_KEY=test-file-key\n', encoding='utf-8')
    assert tp.get_setting('GROQ_API_KEY') == 'test-environment-key'


def test_app_directory_takes_priority_over_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    app = tmp_path / 'app'
    app.mkdir()
    monkeypatch.setattr(tp, '__file__', str(app / 'trip_planner.py'))
    monkeypatch.chdir(tmp_path)
    (app / '.env').write_text('GROQ_API_KEY=test-app-key\n', encoding='utf-8')
    (tmp_path / '.env').write_text('GROQ_API_KEY=test-cwd-key\n', encoding='utf-8')
    assert tp.get_setting('GROQ_API_KEY') == 'test-app-key'


def test_dotenv_added_after_start_is_detected(tmp_path, monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    monkeypatch.setattr(tp, '__file__', str(tmp_path / 'trip_planner.py'))
    monkeypatch.chdir(tmp_path)
    assert tp.get_setting('GROQ_API_KEY') == ''
    (tmp_path / '.env').write_text('GROQ_API_KEY=test-new-key\n', encoding='utf-8')
    assert tp.get_setting('GROQ_API_KEY') == 'test-new-key'
